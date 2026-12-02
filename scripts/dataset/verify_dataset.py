"""Verify saved archive sizes, and optionally their full published SHA-256 hashes."""

import argparse
import json
from pathlib import Path

from scripts.common import DEFAULT_CONFIG, incomplete_files, load_config, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sha256", action="store_true", help="Read every archive and compare published SHA-256.")
    args = parser.parse_args()
    config, root = load_config(args.config)
    manifest_path = root / "reports" / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    expected = {"shards/" + name for name in config["dataset"]["shards"]}
    if (
        manifest["revision"] != config["dataset"]["revision"]
        or manifest["repo_id"] != config["dataset"]["repo_id"]
        or len(files) != 21
        or {item["path"] for item in files} != expected
    ):
        raise RuntimeError("Manifest does not match the configured dataset.")
    missing = incomplete_files(root / "raw", files)
    if missing:
        raise RuntimeError(f"Missing or incomplete archives: {[item['path'] for item in missing]}")
    if args.sha256:
        for index, item in enumerate(files, 1):
            print(f"[{index}/21] Hashing {item['path']}", flush=True)
            if not item.get("sha256"):
                raise RuntimeError(f"No published SHA-256 available: {item['path']}")
            if sha256_file(root / "raw" / item["path"]) != item["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch: {item['path']}. Do not encode this archive.")
    report = {
        "passed": True, "revision": manifest["revision"], "archives": len(files),
        "sha256_verified": args.sha256,
        "note": "File integrity only; trajectory layout and temporal alignment need the next audit.",
    }
    report_name = "archive_hash_check.json" if args.sha256 else "archive_size_check.json"
    write_json(root / "reports" / report_name, report)
    print("ALL 21 ARCHIVES PASSED", "SHA-256 VERIFICATION" if args.sha256 else "SIZE CHECKS")


if __name__ == "__main__":
    main()
