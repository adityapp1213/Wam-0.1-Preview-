"""Read both WAM dataset layouts directly from the published uncompressed TARs."""

from collections import Counter, defaultdict
from io import BytesIO
import json
import re
import tarfile

import numpy as np
from PIL import Image


CHUNK_LENGTH = 8
RGB_DEPTH = ("rgb.png", "depth.npy")
CORE_CAMERAS = ("agentview", "frontview", "birdview")
ROBOCASA_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
ENTRY_PATTERN = re.compile(
    r"^data/final/(level_[01])/((?:[^/]+/)+trajectory_[^/]+)/(.+)$"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frame_path(root, branch, camera, index, filename):
    return f"{root}/{branch}/{camera}/{index:06d}/{filename}"


class Shard:
    def __init__(self, path, only_key=None):
        self.path = path
        self.only_key = only_key
        self.entries = {}
        self.trajectories = {"level_0": set(), "level_1": set()}
        self.level0_frames = defaultdict(Counter)
        self.segments = defaultdict(set)

    def __enter__(self):
        self.data = self.path.open("rb")
        try:
            self.build_index()
        except BaseException:
            self.data.close()
            raise
        return self

    def __exit__(self, *exc):
        self.data.close()

    def build_index(self):
        with tarfile.open(self.path, "r:") as archive:
            while (member := archive.next()) is not None:
                # Keep only the compact offset index, even on older Python versions.
                archive.members.clear()
                name = member.name.removeprefix("./")
                match = ENTRY_PATTERN.fullmatch(name)
                if not match:
                    continue
                level, key, suffix = match.groups()
                if self.only_key and self.only_key != key:
                    continue
                self.trajectories[level].add(key)
                branch = suffix.split("/", 1)[0]
                if level == "level_1" and branch.startswith("segment_"):
                    self.segments[key].add(branch)
                if member.isdir():
                    continue
                require(name not in self.entries, f"Duplicate archive member: {name}")
                if member.islnk():
                    self.entries[name] = member.linkname.removeprefix("./")
                elif member.isreg():
                    self.entries[name] = (member.offset_data, member.size)
                else:
                    raise ValueError(f"Unsupported archive entry: {name}")
                if level == "level_0" and branch in ("frames", "input", "observation"):
                    self.level0_frames[key][branch] += 1

    def location(self, name):
        seen = set()
        while True:
            require(name not in seen, f"Hardlink cycle: {name}")
            seen.add(name)
            if name not in self.entries:
                raise ValueError(f"Missing archive member: {name}")
            entry = self.entries[name]
            if isinstance(entry, tuple):
                return entry
            name = entry

    def read(self, name):
        offset, size = self.location(name)
        self.data.seek(offset)
        content = self.data.read(size)
        require(len(content) == size and size > 0, f"Truncated or empty payload: {name}")
        return content

    def array(self, path):
        return np.load(BytesIO(self.read(path)), allow_pickle=False)

    def json(self, path):
        return json.loads(self.read(path))

    def compare_frames(self, first, second, filename):
        if self.location(first) == self.location(second):
            return
        first_bytes = self.read(first)
        second_bytes = self.read(second)
        if first_bytes == second_bytes:
            return
        if filename == "depth.npy":
            matches = np.array_equal(
                np.load(BytesIO(first_bytes), allow_pickle=False),
                np.load(BytesIO(second_bytes), allow_pickle=False),
            )
        else:
            with Image.open(BytesIO(first_bytes)) as left, Image.open(BytesIO(second_bytes)) as right:
                matches = np.array_equal(np.asarray(left.convert("RGB")), np.asarray(right.convert("RGB")))
        require(matches, f"{filename} mismatch: {first} vs {second}")


class Trajectory:
    def __init__(self, shard, key):
        self.shard = shard
        self.key = key
        self.root = f"data/final/level_0/{key}"
        self.level1 = f"data/final/level_1/{key}"
        self.metadata = shard.json(f"{self.root}/metadata.json")
        self.actions = shard.array(f"{self.root}/action.npy")
        self.input_state = shard.array(f"{self.root}/input_state.npy")
        self.observation_state = shard.array(f"{self.root}/observation_state.npy")
        self.transition_count = len(self.actions)
        self.chunk_count = self.transition_count // CHUNK_LENGTH
        self.continuous = key.startswith("normal/robocasa/")
        expected_cameras = ROBOCASA_CAMERAS if self.continuous else CORE_CAMERAS
        self.cameras = tuple(self.metadata.get("cameras", ()))
        require(len(self.cameras) == 3 and set(self.cameras) == set(expected_cameras),
                f"Unexpected cameras for {key}: {self.cameras}")

    def frame(self, time, camera, filename):
        """Return a canonical Level 0 frame at a state index from 0 through T."""
        if self.continuous:
            return frame_path(self.root, "frames", camera, time, filename)
        if time == self.transition_count:
            return frame_path(self.root, "observation", camera, time - 1, filename)
        return frame_path(self.root, "input", camera, time, filename)

    def audit_level0(self):
        count = self.transition_count
        require(count > 0 and self.actions.shape == (count, 7)
                and self.actions.dtype == np.float32 and np.isfinite(self.actions).all(),
                f"Invalid Level 0 actions: {self.key}")
        require(self.input_state.ndim == 2 and self.input_state.shape == self.observation_state.shape
                and len(self.input_state) == count and np.isfinite(self.input_state).all()
                and np.isfinite(self.observation_state).all(), f"Invalid Level 0 states: {self.key}")
        require(np.array_equal(self.observation_state[:-1], self.input_state[1:]),
                f"Level 0 state chain breaks: {self.key}")
        require(self.metadata.get("transition_count", self.metadata.get("transitions")) == count,
                f"Level 0 metadata count mismatch: {self.key}")
        if self.continuous:
            require(self.metadata.get("frames") == count + 1, f"RoboCasa metadata frame count: {self.key}")

        expected = {"input": count * 6, "observation": count * 6}
        if self.continuous:
            expected["frames"] = (count + 1) * 6
        require(self.shard.level0_frames[self.key] == expected,
                f"Unexpected Level 0 frame entries for {self.key}: {self.shard.level0_frames[self.key]}")

        for camera in self.cameras:
            for filename in RGB_DEPTH:
                for time in range(count + 1):
                    canonical = self.frame(time, camera, filename)
                    require(self.shard.location(canonical)[1] > 0, f"Empty frame: {canonical}")
                for step in range(count):
                    before = frame_path(self.root, "input", camera, step, filename)
                    after = frame_path(self.root, "observation", camera, step, filename)
                    self.shard.compare_frames(before, self.frame(step, camera, filename), filename)
                    self.shard.compare_frames(after, self.frame(step + 1, camera, filename), filename)

    def audit_level1(self):
        expected = {f"segment_{index:06d}" for index in range(self.chunk_count)}
        require(self.shard.segments[self.key] == expected,
                f"Unexpected Level 1 segment IDs for {self.key}")
        manifest_path = f"{self.level1}/manifest.json"
        if manifest_path in self.shard.entries:
            manifest = self.shard.json(manifest_path)
            require(manifest["chunk_count"] == self.chunk_count and manifest["chunk_length"] == CHUNK_LENGTH,
                    f"Wrong Level 1 manifest counts: {self.key}")
        elif self.continuous:
            require(self.metadata.get("level_1_chunks") == self.chunk_count,
                    f"Wrong RoboCasa chunk count: {self.key}")
        for index in range(self.chunk_count):
            segment = f"{self.level1}/segment_{index:06d}"
            start = index * CHUNK_LENGTH
            goal = start + CHUNK_LENGTH
            metadata = self.shard.json(f"{segment}/metadata.json")
            if self.continuous:
                indices = (metadata["start_frame"], metadata["subgoal_frame"])
            else:
                indices = (metadata["start_transition"], metadata["end_transition"] + 1)
            require(indices == (start, goal) and metadata["chunk_length"] == CHUNK_LENGTH,
                    f"Wrong Level 1 metadata endpoints: {segment}")
            for name, expected_array in (
                ("action_block", self.actions[start:goal]),
                ("start_state", self.input_state[start]),
                ("subgoal_state", self.observation_state[goal - 1]),
            ):
                array = self.shard.array(f"{segment}/{name}.npy")
                require(np.array_equal(array, expected_array), f"Level 1 {name} mismatch: {segment}")
            for branch, time in (("input", start), ("subgoal", goal)):
                for camera in self.cameras:
                    for filename in RGB_DEPTH:
                        self.shard.compare_frames(
                            frame_path(segment, branch, camera, 0, filename),
                            self.frame(time, camera, filename),
                            filename,
                        )
