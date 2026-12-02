"""Shared paths and integrity helpers. This module needs only Python itself."""

import argparse
import hashlib
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config.json"
GIB = 1024 ** 3


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(os.path.expandvars(config["work_root"])).expanduser().resolve()
    names = config["dataset"]["shards"]
    if len(names) != 21 or len(set(names)) != 21:
        raise ValueError("Configuration must specify 21 distinct dataset shards.")
    if any(Path(name).name != name or not name.endswith(".tar") for name in names):
        raise ValueError("Shard names must be plain .tar filenames.")
    return config, root


def write_json(path, value):
    """Replace a report only after its complete JSON has been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_shards(siblings, names):
    by_name = {item.rfilename: item for item in siblings}
    paths = ["shards/" + name for name in names]
    missing = [path for path in paths if path not in by_name]
    if missing:
        raise ValueError(f"Dataset revision is missing shards: {missing}")
    files = []
    for path in paths:
        item = by_name[path]
        if item.size is None or item.size <= 0:
            raise ValueError(f"Missing or invalid published size: {path}")
        lfs = getattr(item, "lfs", None)
        digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        files.append({"path": path, "bytes": item.size, "sha256": digest})
    return files


def incomplete_files(destination, files):
    return [
        item for item in files
        if not (destination / item["path"]).is_file()
        or (destination / item["path"]).stat().st_size != item["bytes"]
    ]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--print-root", action="store_true")
    args = parser.parse_args()
    _, work_root = load_config(args.config)
    print(work_root)
