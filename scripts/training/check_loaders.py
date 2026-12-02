"""Check coverage, temporal alignment, and real Level 0 and Level 1 batches."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.common import DEFAULT_CONFIG, load_config
from scripts.dataset.split_dataset import feature_root, read_json, source_group
from .training_data import CHUNK_LENGTH, TrajectoryBatchSampler, WAMDataset


def check_sampler(dataset, sampler):
    seen = bytearray(len(dataset))
    for batch in sampler:
        for index in batch:
            if seen[index]:
                raise ValueError(f"Sampler repeated dataset index {index}.")
            seen[index] = 1
    if not all(seen):
        raise ValueError("Sampler omitted examples.")


def check_endpoints(level0, level1):
    # For each source, check both a window that reaches the final frame and
    # one followed by a short tail, wherever the split contains them.
    checked = set()
    for position, row in enumerate(level1.rows):
        if not row["level_1_start_frames"]:
            continue
        group = (source_group(row["trajectory"]), row["transitions"] % CHUNK_LENGTH == 0)
        if group in checked:
            continue
        checked.add(group)
        for chunk_index in {0, len(row["level_1_start_frames"]) - 1}:
            chunk = level1[level1.offsets[position] + chunk_index]
            start = row["level_1_start_frames"][chunk_index]
            offset = level0.offsets[position] + start
            primitive = [level0[offset + step] for step in range(CHUNK_LENGTH)]
            torch.testing.assert_close(chunk["action_chunk"], torch.stack([step["action"] for step in primitive]), rtol=0, atol=0)
            for kind in ("global", "spatial"):
                torch.testing.assert_close(chunk[f"start_{kind}"], primitive[0][f"input_{kind}"], rtol=0, atol=0)
                torch.testing.assert_close(chunk[f"target_{kind}"], primitive[-1][f"target_{kind}"], rtol=0, atol=0)
    if {source for source, _ in checked} != {"normal", "random", "robocasa"}:
        raise ValueError("Expected alignment examples from normal, random, and RoboCasa.")
    return len(checked)


def check_batch(dataset, split, device):
    sampler = TrajectoryBatchSampler(dataset, batch_size=16, shuffle=split == "train")
    check_sampler(dataset, sampler)
    batch = next(iter(DataLoader(dataset, batch_sampler=sampler, num_workers=0)))
    start = "input" if dataset.level == 0 else "start"
    action = "action" if dataset.level == 0 else "action_chunk"
    n = batch[action].shape[0]
    expected = {
        f"{start}_global": (n, 3, 384),
        f"{start}_spatial": (n, 3, 8, 8, 384),
        "target_global": (n, 3, 384),
        "target_spatial": (n, 3, 8, 8, 384),
        action: (n, 7) if dataset.level == 0 else (n, CHUNK_LENGTH, 7),
    }
    for name, shape in expected.items():
        tensor = batch[name].to(device)
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid {split} Level {dataset.level} batch tensor {name}.")
    print(f"{split} Level {dataset.level}: {len(dataset):,} samples | {action} {expected[action]} | "
          f"target spatial {expected['target_spatial']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = feature_root(config)
    index = read_json(root / "dataset_index.json")
    plan = read_json(root / "train_val_split.json")
    for row in index["trajectories"]:
        if not (root / row["file"]).is_file():
            raise FileNotFoundError(root / row["file"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Batch verification device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    totals = [0, 0]
    for split in ("train", "validation"):
        datasets = [WAMDataset(root, split, level) for level in (0, 1)]
        print(f"{split}: aligned Level 1 endpoints and actions across {check_endpoints(*datasets)} source/tail groups")
        for level, dataset in enumerate(datasets):
            if len(dataset) != plan["splits"][split]["counts"][f"level_{level}"]:
                raise ValueError(f"Manifest count mismatch for {split} Level {level}.")
            check_batch(dataset, split, device)
            totals[level] += len(dataset)
    if totals != [index["totals"]["transitions"], index["totals"]["chunks"]]:
        raise ValueError("The loaders do not cover the full encoded dataset.")
    print("BOTH LEVELS PASSED LOADER CHECKS")


if __name__ == "__main__":
    main()
