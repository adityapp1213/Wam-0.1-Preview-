"""Create a reproducible trajectory split from the completed encoding index."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.common import DEFAULT_CONFIG, load_config, sha256_file, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def feature_root(config):
    return Path(config["encoding"]["output_dir"]).expanduser().resolve()


def source_group(key):
    mode, *task, _trajectory = key.split("/")
    return "robocasa" if task[0] == "robocasa" else mode


def summarize(rows):
    return dict(Counter(source_group(row["trajectory"]) for row in rows))


def validation_keys(rows, seed, fraction):
    # RoboCasa contributes one demonstration per task in this release. Hold out
    # complete tasks there, and stratify the core tasks by normal/random mode.
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["trajectory"]
        family = source_group(key)
        task = key.rsplit("/", 1)[0]
        group = task if family == "robocasa" else key
        stratum = family if family == "robocasa" else task
        strata[stratum][group].append(key)

    held_out = set()
    for groups in strata.values():
        ordered = sorted(groups, key=lambda key: sha256(f"{seed}:{key}".encode()).digest())
        if len(ordered) < 2:
            continue
        count = min(len(ordered) - 1, max(1, int(len(ordered) * fraction + 0.5)))
        for group in ordered[:count]:
            held_out.update(groups[group])
    return held_out


def write_split(root, seed=42, fraction=0.10):
    index_path = root / "dataset_index.json"
    index = read_json(index_path)
    progress = read_json(root / "encoding_progress.json")
    rows = index["trajectories"]
    keys = {row["trajectory"] for row in rows}
    if (
        progress["status"] != "complete"
        or progress["revision"] != index["revision"]
        or progress["completed"] != index["totals"]
        or len(keys) != len(rows) or len(rows) != index["totals"]["trajectories"]
    ):
        raise ValueError("The encoded dataset must be complete before splitting.")
    held_out = validation_keys(rows, seed, fraction)
    split = {"train": [], "validation": []}
    for row in rows:
        split["validation" if row["trajectory"] in held_out else "train"].append(row)
    if not all(split.values()):
        raise ValueError("Both splits must have trajectories.")

    result = {
        "schema": "wam-0.1-trajectory-split-v1",
        "revision": index["revision"],
        "index_sha256": sha256_file(index_path),
        "seed": seed,
        "target_validation_fraction": fraction,
        "splits": {},
    }
    for name, members in split.items():
        result["splits"][name] = {
            "trajectories": sorted(row["trajectory"] for row in members),
            "counts": {
                "trajectories": len(members),
                "level_0": sum(row["transitions"] for row in members),
                "level_1": sum(len(row["level_1_start_frames"]) for row in members),
                "by_source": summarize(members),
            },
        }
        counts = result["splits"][name]["counts"]
        print(f"{name}: {counts['trajectories']:,} trajectories, {counts['level_0']:,} Level 0, "
              f"{counts['level_1']:,} Level 1 | {counts['by_source']}")
    output = root / "train_val_split.json"
    write_json(output, result)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one.")
    config, _ = load_config(args.config)
    write_split(feature_root(config), args.seed, args.validation_fraction)


if __name__ == "__main__":
    main()
