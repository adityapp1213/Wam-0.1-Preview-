"""Download all 21 WAM archives at the fixed original dataset revision."""

import argparse
from pathlib import Path
import shutil

from scripts.common import DEFAULT_CONFIG, GIB, incomplete_files, load_config, select_shards, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--plan-only", action="store_true", help="Inspect sizes without downloading archives.")
    args = parser.parse_args()
    config, root = load_config(args.config)
    dataset = config["dataset"]
    destination = root / "raw"
    destination.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().repo_info(
        dataset["repo_id"], repo_type="dataset",
        revision=dataset["revision"], files_metadata=True,
    )
    if info.sha != dataset["revision"]:
        raise RuntimeError("The Hub returned a different dataset revision.")
    files = select_shards(info.siblings, dataset["shards"])
    remaining = sum(item["bytes"] for item in incomplete_files(destination, files))
    free = shutil.disk_usage(destination).free
    print("Dataset:", dataset["repo_id"], flush=True)
    print("Revision:", info.sha, flush=True)
    print("Shards:", len(files), flush=True)
    print(f"Total archives: {sum(item['bytes'] for item in files) / GIB:.2f} GiB")
    print(f"Remaining download (upper bound): {remaining / GIB:.2f} GiB")
    print(f"Free local disk: {free / GIB:.2f} GiB")
    print("Destination:", destination, flush=True)

    manifest = {"repo_id": dataset["repo_id"], "revision": info.sha, "files": files}
    write_json(root / "reports" / "dataset_manifest.json", manifest)
    if args.plan_only:
        return
    if remaining and free < remaining + dataset["disk_reserve_gib"] * GIB:
        raise RuntimeError("Insufficient free space for archives plus reserve.")

    snapshot_download(
        repo_id=dataset["repo_id"], repo_type="dataset", revision=info.sha,
        allow_patterns=[item["path"] for item in files], local_dir=destination,
        max_workers=dataset["download_workers"],
    )
    missing = incomplete_files(destination, files)
    if missing:
        raise RuntimeError(f"Missing or incomplete archives: {[item['path'] for item in missing]}")
    write_json(root / "reports" / "download_check.json", {
        "revision": info.sha, "complete_size_matches": len(files),
        "verification": "published file sizes only; run verify_dataset.py --sha256 next",
    })
    print("ALL 21 SHARDS DOWNLOADED; PUBLISHED FILE SIZES MATCH")
    print("Next: verify_dataset.py --sha256")


if __name__ == "__main__":
    main()
