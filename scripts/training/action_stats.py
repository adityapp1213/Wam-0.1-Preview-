"""Audit saved action layouts and fit controller-specific scales on training data."""

import argparse
from pathlib import Path

import torch

from scripts.common import DEFAULT_CONFIG, load_config, sha256_file, write_json
from scripts.dataset.split_dataset import feature_root, read_json, source_group


CONTROLLERS = ("robosuite", "robocasa")
ACTION_LAYOUT = ("dx", "dy", "dz", "d_rx_axis_angle", "d_ry_axis_angle", "d_rz_axis_angle", "gripper")


def build_action_stats(root):
    index_path = root / "dataset_index.json"
    split_path = root / "train_val_split.json"
    index, split = read_json(index_path), read_json(split_path)
    if split["index_sha256"] != sha256_file(index_path):
        raise ValueError("Training split does not match the feature index.")
    training = set(split["splits"]["train"]["trajectories"])
    counts = dict.fromkeys(CONTROLLERS, 0)
    sums = {name: torch.zeros(7, dtype=torch.float64) for name in CONTROLLERS}
    squares = {name: torch.zeros(7, dtype=torch.float64) for name in CONTROLLERS}
    minima = {name: torch.full((7,), torch.inf) for name in CONTROLLERS}
    maxima = {name: torch.full((7,), -torch.inf) for name in CONTROLLERS}
    for row in index["trajectories"]:
        data = torch.load(root / row["file"], map_location="cpu", mmap=True, weights_only=True)
        key = row["trajectory"]
        metadata, actions = data["metadata"], data["actions"]
        if tuple(metadata["action_layout"]) != ACTION_LAYOUT or actions.shape != (row["transitions"], 7):
            raise ValueError(f"Unexpected action layout for {key}.")
        if not torch.isfinite(actions).all():
            raise ValueError(f"Non-finite actions in {key}.")
        controller = "robocasa" if source_group(key) == "robocasa" else "robosuite"
        if controller == "robocasa" and metadata.get("official_action_dim") != 12:
            raise ValueError(f"Unexpected RoboCasa source format for {key}.")
        if key in training:
            values = actions.double()
            counts[controller] += len(values)
            sums[controller] += values.sum(0)
            squares[controller] += values.square().sum(0)
            minima[controller] = torch.minimum(minima[controller], actions.amin(0))
            maxima[controller] = torch.maximum(maxima[controller], actions.amax(0))
    statistics = {}
    for name in CONTROLLERS:
        if not counts[name]:
            raise ValueError(f"No training actions for {name}.")
        mean = sums[name] / counts[name]
        std = (squares[name] / counts[name] - mean.square()).clamp_min(0).sqrt()
        statistics[name] = {
            "count": counts[name], "mean": mean.tolist(), "scale": std.clamp_min(0.01).tolist(),
            "min": minima[name].tolist(), "max": maxima[name].tolist(),
        }
        print(f"{name}: {counts[name]:,} training actions | std {std.round(decimals=4).tolist()}")
    result = {
        "split_sha256": sha256_file(split_path), "action_layout": list(ACTION_LAYOUT),
        "trajectories_checked": len(index["trajectories"]), "controllers": statistics,
    }
    write_json(root / "action_stats.json", result)
    print(f"Action audit passed for {result['trajectories_checked']:,} trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    build_action_stats(feature_root(config))


if __name__ == "__main__":
    main()
