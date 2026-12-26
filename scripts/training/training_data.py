"""PyTorch datasets for single actions and aligned eight-action chunks."""

from bisect import bisect_right
from collections import OrderedDict
from itertools import accumulate
import random

import torch
from training.state_mapping import joint_target
from torch.utils.data import Dataset, Sampler

from scripts.common import sha256_file
from scripts.dataset.split_dataset import read_json, source_group


CHUNK_LENGTH = 8
SOURCES = ("normal", "random", "robocasa")
CAMERAS = (
    "agentview", "frontview", "birdview",
    "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand",
)


class WAMDataset(Dataset):
    def __init__(self, root, split, level, cache_size=4, *, context=False, rollout_steps=1, state_targets=False):
        if split not in ("train", "validation") or level not in (0, 1) or cache_size < 1:
            raise ValueError("Specify train or validation, level 0 or 1, and a positive cache size.")
        self.root = root
        self.level = level
        self.cache_size = cache_size
        if rollout_steps < 1 or (level == 1 and rollout_steps != 1):
            raise ValueError("Only Level 0 supports multi-step training samples.")
        self.state_targets = state_targets
        self.context = context
        self.rollout_steps = rollout_steps
        self.cache = OrderedDict()
        index_path = root / "dataset_index.json"
        index = read_json(index_path)
        plan = read_json(root / "train_val_split.json")
        if plan["revision"] != index["revision"] or plan["index_sha256"] != sha256_file(index_path):
            raise ValueError("The split belongs to a different dataset index.")
        keys = {row["trajectory"] for row in index["trajectories"]}
        train = plan["splits"]["train"]["trajectories"]
        validation = plan["splits"]["validation"]["trajectories"]
        if set(train) & set(validation) or set(train) | set(validation) != keys or len(train) + len(validation) != len(keys):
            raise ValueError("The train and validation sets must partition the dataset without overlap.")
        members = set(plan["splits"][split]["trajectories"])
        self.rows = [row for row in index["trajectories"] if row["trajectory"] in members]
        if context:
            self.contexts = [
                {
                    "camera_ids": torch.tensor([CAMERAS.index(camera) for camera in row["cameras"]]),
                    "source_id": SOURCES.index(source_group(row["trajectory"])),
                }
                for row in self.rows
            ]
        sizes = (
            row["transitions"] if level == 0 else len(row["level_1_start_frames"])
            for row in self.rows
        )
        self.offsets = list(accumulate(sizes, initial=0))

    def __len__(self):
        return self.offsets[-1]

    def _read_trajectory(self, row):
        key = row["trajectory"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        data = torch.load(self.root / row["file"], map_location="cpu", mmap=True, weights_only=True)
        frames, transitions = row["frames"], row["transitions"]
        g, s, a = (data[name] for name in ("global_features", "spatial_features", "actions"))
        if (g.shape != (frames, 3, 384) or s.shape != (frames, 3, 8, 8, 384)
                or a.shape != (transitions, 7) or data["camera_order"] != row["cameras"]
                or g.dtype != torch.float16 or s.dtype != torch.float16 or a.dtype != torch.float32):
            raise ValueError(f"Encoded tensors disagree with the index for {key}.")
        self.cache[key] = data
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return data

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        trajectory_index = bisect_right(self.offsets, index) - 1
        row = self.rows[trajectory_index]
        sample = index - self.offsets[trajectory_index]
        data = self._read_trajectory(row)
        global_features, spatial_features = data["global_features"], data["spatial_features"]
        context = self.contexts[trajectory_index] if self.context else {}
        if self.state_targets:
            task = row["trajectory"].split("/")[1]
            first = sample if self.level == 0 else row["level_1_start_frames"][sample]
            end = first + (1 if self.level == 0 else CHUNK_LENGTH)
            context = {**context, **joint_target(data, task, first, end)}
        if self.level == 0:
            result = {
                "input_global": global_features[sample],
                "input_spatial": spatial_features[sample],
                "action": data["actions"][sample],
                "target_global": global_features[sample + 1],
                "target_spatial": spatial_features[sample + 1],
                **context,
            }
            if self.rollout_steps > 1:
                # Keep terminal transitions in the one-step loss. Mask later
                # steps that would cross the end of the trajectory.
                steps = torch.arange(sample + 1, sample + self.rollout_steps)
                valid = steps < row["transitions"]
                steps = steps.clamp_max(row["transitions"] - 1)
                result.update(
                    rollout_actions=data["actions"][steps],
                    rollout_global=global_features[steps + 1],
                    rollout_spatial=spatial_features[steps + 1],
                    rollout_valid=valid,
                )
            return result
        start = row["level_1_start_frames"][sample]
        end = start + CHUNK_LENGTH
        return {
            "start_global": global_features[start],
            "start_spatial": spatial_features[start],
            "action_chunk": data["actions"][start:end],
            "target_global": global_features[end],
            "target_spatial": spatial_features[end],
            **context,
        }


class TrajectoryBatchSampler(Sampler):
    """Shuffle trajectory order and samples while keeping batches local to a file."""

    def __init__(self, dataset, batch_size, shuffle=False, seed=42):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, epoch, start_batch=0):
        self.epoch = epoch
        self.start_batch = start_batch

    def __len__(self):
        return sum(
            (stop - start + self.batch_size - 1) // self.batch_size
            for start, stop in zip(self.dataset.offsets, self.dataset.offsets[1:])
        ) - self.start_batch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        trajectories = list(range(len(self.dataset.rows)))
        if self.shuffle:
            rng.shuffle(trajectories)
        skipped = self.start_batch
        for position in trajectories:
            indices = list(range(self.dataset.offsets[position], self.dataset.offsets[position + 1]))
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                if skipped:
                    skipped -= 1
                    continue
                yield indices[start:start + self.batch_size]
