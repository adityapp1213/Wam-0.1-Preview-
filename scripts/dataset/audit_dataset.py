"""Check every Level 0 transition and Level 1 chunk without extracting the TARs."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from scripts.common import DEFAULT_CONFIG, load_config, write_json
from .archive_data import Shard, Trajectory, require


EXPECTED_TOTALS = {"trajectories": 1826, "transitions": 300029, "chunks": 36699}


def audit_shard(path, seen_keys):
    counts = Counter()
    with Shard(path) as shard:
        level0, level1 = (shard.trajectories[level] for level in ("level_0", "level_1"))
        require(level0 and level1 <= level0, f"Empty shard or orphaned Level 1 trajectory: {path.name}")
        require(not level0 & seen_keys, f"Duplicate trajectory across shards: {path.name}")
        seen_keys.update(level0)
        for key in sorted(level0):
            trajectory = Trajectory(shard, key)
            trajectory.audit_level0()
            trajectory.audit_level1()
            counts.update(trajectories=1, transitions=trajectory.transition_count, chunks=trajectory.chunk_count)
    return dict(counts), min(level0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--shard", help="Audit one configured archive, for a quick check.")
    args = parser.parse_args()
    config, root = load_config(args.config)
    dataset = config["dataset"]
    names = dataset["shards"]
    if args.shard and args.shard not in names:
        parser.error("--shard must be a filename listed in config.json")
    names = [args.shard] if args.shard else names
    report_name = "dataset_audit_" + Path(args.shard).stem if args.shard else "dataset_audit"
    report_path = root / "reports" / f"{report_name}.json"
    report = {"passed": False, "revision": dataset["revision"], "shards": {}}
    totals = Counter()
    seen_keys = set()
    start = perf_counter()
    write_json(report_path, report)
    try:
        for index, name in enumerate(names, 1):
            print(f"[{index}/{len(names)}] Auditing {name}", flush=True)
            counts, sample_key = audit_shard(root / "raw" / "shards" / name, seen_keys)
            totals.update(counts)
            report["shards"][name] = {**counts, "sample_key": sample_key}
            print(f"  {counts['trajectories']:,} trajectories, {counts['transitions']:,} transitions, "
                  f"{counts['chunks']:,} aligned chunks", flush=True)
        if not args.shard:
            require(totals == EXPECTED_TOTALS, f"Published counts mismatch: {dict(totals)}")
    except Exception as error:
        report["error"] = str(error)
        write_json(report_path, report)
        raise

    report.update(passed=True, totals=dict(totals), elapsed_seconds=round(perf_counter() - start, 2))
    write_json(report_path, report)
    print("LEVEL 0 AND LEVEL 1 AUDIT PASSED")
    print(f"{totals['trajectories']:,} trajectories | {totals['transitions']:,} transitions | "
          f"{totals['chunks']:,} chunks")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
