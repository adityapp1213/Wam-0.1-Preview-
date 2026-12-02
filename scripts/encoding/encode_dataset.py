"""Encode the full audited WAM dataset, with one durable checkpoint per trajectory."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from time import perf_counter

import torch
import torchvision

from scripts.common import DEFAULT_CONFIG, GIB, incomplete_files, load_config, sha256_file, write_json
from scripts.dataset.archive_data import CHUNK_LENGTH, Shard, Trajectory, require
from .benchmark_gpu import FEATURE_DIM, FEATURE_GRID, IMAGE_SIZE, encode_trajectory, save_and_verify


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audited_archives(root, dataset):
    revision = dataset["revision"]
    names = set(dataset["shards"])
    manifest = read_json(root / "reports" / "dataset_manifest.json")
    audit = read_json(root / "reports" / "dataset_audit.json")
    hashes = read_json(root / "reports" / "archive_hash_check.json")
    require(audit["passed"] and audit["revision"] == revision and set(audit["shards"]) == names,
            "Run 'bash run.sh audit' for the configured dataset.")
    require(hashes["passed"] and hashes["sha256_verified"] and hashes["revision"] == revision,
            "Run 'bash run.sh verify' for the configured dataset.")

    files = manifest["files"]
    require(manifest["revision"] == revision and manifest["repo_id"] == dataset["repo_id"]
            and len(files) == len(names) and {item["path"] for item in files} == {f"shards/{n}" for n in names},
            "Archive manifest differs from the configured dataset.")
    missing = incomplete_files(root / "raw", files)
    require(not missing, f"Missing or changed archives: {[item['path'] for item in missing]}")
    # Starting with smaller archives gives quick feedback on a new run.
    archives = [root / "raw" / item["path"] for item in sorted(files, key=lambda item: item["bytes"])]
    return archives, audit


def feature_path(key):
    parts = PurePosixPath(key).parts
    require(len(parts) >= 3 and parts[0] in ("normal", "random") and ".." not in parts
            and "\\" not in key and parts[-1].startswith("trajectory_"),
            f"Invalid trajectory key: {key}")
    return Path("level_0", *parts).with_suffix(".pt")


def counts(records):
    return Counter(
        trajectories=len(records),
        transitions=sum(row["transitions"] for row in records.values()),
        chunks=sum(row["chunks"] for row in records.values()),
    )


def matches_totals(records, expected):
    actual = counts(records)
    return all(actual[name] == expected[name] for name in ("trajectories", "transitions", "chunks"))


def current_records(checkpoint, destination):
    if not checkpoint.is_file():
        return {}
    records = {}
    for key, row in read_json(checkpoint).items():
        path = destination / feature_path(key)
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if path.is_file() and stat.st_size == row["bytes"] and stat.st_mtime_ns == row["mtime_ns"]:
            records[key] = row
    return records


def encoder_identity(root, dataset, model_name):
    source = root / "third_party" / "dinov2"
    weights = root / "models" / "torch_hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
    require(weights.is_file(), "DINOv2 weights are missing. Run 'bash run.sh check'.")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    return {
        "schema": "wam-0.1-dinov2-trajectory-v1",
        "dataset": dataset["repo_id"],
        "revision": dataset["revision"],
        "model": model_name,
        "dinov2_source_commit": commit,
        "weights_sha256": sha256_file(weights),
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "resize": [IMAGE_SIZE, IMAGE_SIZE],
        "pixel_normalization": "ImageNet",
        "global_feature": "CLS token",
        "pooled_patch_grid": [FEATURE_GRID, FEATURE_GRID],
        "dtype": "float16",
        "chunk_length": CHUNK_LENGTH,
    }


def write_index(path, records, totals, revision):
    rows = []
    for key, record in sorted(records.items()):
        rows.append({
            "trajectory": key,
            "archive": record["archive"],
            "file": feature_path(key).as_posix(),
            "cameras": record["cameras"],
            "transitions": record["transitions"],
            "frames": record["transitions"] + 1,
            "level_1_start_frames": list(range(0, CHUNK_LENGTH * record["chunks"], CHUNK_LENGTH)),
        })
    write_json(path, {
        "schema": "wam-0.1-local-encoding-index-v1",
        "revision": revision,
        "totals": dict(totals),
        "level_0": "For transition t, use features[t], actions[t], and features[t+1].",
        "level_1": "For each start t, use features[t], actions[t:t+8], and features[t+8].",
        "trajectories": rows,
    })


def encode_all(config, root, destination, max_new):
    dataset = config["dataset"]
    archives, audit = audited_archives(root, dataset)
    targets = audit["totals"]
    model_name = config["model"]["name"]
    require(model_name == "dinov2_vits14", "The encoder expects DINOv2 ViT-S/14.")
    batch = config["encoding"]["batch_images"]
    require(isinstance(batch, int) and batch > 0, "batch_images must be a positive integer.")
    identity = encoder_identity(root, dataset, model_name)
    identity_path = destination / "encoder_config.json"
    if identity_path.is_file():
        require(read_json(identity_path) == identity,
                "This output directory uses different encoder settings. Restore them or choose a new output_dir.")
    else:
        require(not (destination / "level_0").exists() and not (destination / "checkpoints").exists(),
                "This directory has existing features without an encoder config. Choose a new output_dir.")
        write_json(identity_path, identity)

    checkpoints = destination / "checkpoints"
    checkpoint_paths = {path.name: checkpoints / f"{path.stem}.json" for path in archives}
    saved = {name: current_records(path, destination) for name, path in checkpoint_paths.items()}
    totals = Counter()
    for rows in saved.values():
        totals.update(counts(rows))
    pending_frames = targets["transitions"] + targets["trajectories"] - totals["transitions"] - totals["trajectories"]
    expected_bytes = pending_frames * 3 * (1 + FEATURE_GRID ** 2) * FEATURE_DIM * 2
    free = shutil.disk_usage(destination).free
    print(f"Resuming with {totals['trajectories']:,}/{targets['trajectories']:,} verified trajectories.")
    print(f"Remaining feature payload: {expected_bytes / GIB:.2f} GiB | Drive free: {free / GIB:.2f} GiB")
    require(pending_frames <= 0 or free >= expected_bytes + 5 * GIB,
            "Insufficient space for the remaining features, metadata, and working reserve.")
    progress_path = destination / "encoding_progress.json"
    index_path = destination / "dataset_index.json"
    if pending_frames > 0:
        index_path.unlink(missing_ok=True)
    new = 0
    start = perf_counter()
    model = None

    def progress(status, shard=None):
        write_json(progress_path, {
            "status": status,
            "revision": dataset["revision"],
            "current_shard": shard,
            "completed": dict(totals),
            "expected": targets,
            "new_this_run": new,
            "elapsed_seconds": round(perf_counter() - start, 2),
        })

    active = None
    try:
        progress("running")
        for index, path in enumerate(archives, 1):
            rows = saved[path.name]
            expected = audit["shards"][path.name]
            if matches_totals(rows, expected):
                print(f"[{index}/21] {path.name} already complete")
                continue
            active = path.name
            progress("running", active)
            print(f"[{index}/21] Indexing {active} ({len(rows)} saved)")
            with Shard(path) as shard:
                keys = shard.trajectories["level_0"]
                require(len(keys) == expected["trajectories"] and rows.keys() <= keys,
                        f"Trajectory keys differ from the audit for {active}.")
                for key in sorted(keys - rows.keys()):
                    if max_new is not None and new >= max_new:
                        progress("paused", active)
                        print(f"Stopped at requested limit after {new} new trajectories.")
                        return
                    if model is None:
                        require(torch.cuda.is_available(), "CUDA is unavailable. Run 'bash run.sh check'.")
                        print(f"GPU: {torch.cuda.get_device_name(0)} | {batch} images per batch")
                        torch.hub.set_dir(str(root / "models" / "torch_hub"))
                        source = root / "third_party" / "dinov2"
                        model = torch.hub.load(str(source), model_name, source="local", pretrained=True)
                        model = model.eval().requires_grad_(False).cuda()
                    trajectory = Trajectory(shard, key)
                    output = destination / feature_path(key)
                    features = encode_trajectory(model, trajectory, batch)
                    save_and_verify(features, output, durable=True)
                    del features

                    stat = output.stat()
                    rows[key] = {
                        "archive": active,
                        "transitions": trajectory.transition_count,
                        "chunks": trajectory.chunk_count,
                        "cameras": list(trajectory.cameras),
                        "bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                    }
                    write_json(checkpoint_paths[active], rows)
                    totals.update(trajectories=1, transitions=trajectory.transition_count, chunks=trajectory.chunk_count)
                    new += 1
                    progress("running", active)
                    if new == 1 or new % 10 == 0 or len(rows) == expected["trajectories"]:
                        print(f"  {totals['trajectories']:,}/{targets['trajectories']:,} trajectories | {key}")
            require(matches_totals(rows, expected), f"Encoded counts differ from the audit for {active}.")
        all_records = {key: row for rows in saved.values() for key, row in rows.items()}
        require(matches_totals(all_records, targets), "Final encoded totals differ from the dataset audit.")
        write_index(index_path, all_records, counts(all_records), dataset["revision"])
    except KeyboardInterrupt:
        progress("paused", active)
        raise
    except Exception:
        progress("failed", active)
        raise
    progress("complete")
    print(f"ENCODING COMPLETE | {totals['trajectories']:,} trajectories | "
          f"{totals['transitions']:,} transitions | {totals['chunks']:,} chunks")
    print(f"Dataset index: {index_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-new", type=int, help="Stop after this many new trajectories.")
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 1:
        parser.error("--max-new must be positive")
    config, root = load_config(args.config)
    destination = Path(config["encoding"]["output_dir"]).expanduser().resolve()
    c_drive = Path("/mnt/c")
    if destination.is_relative_to(c_drive):
        require(c_drive.is_mount(), "C: is not mounted at /mnt/c.")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".encoding.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Encoding is already running in {destination}.") from error
        encode_all(config, root, destination, args.max_new)


if __name__ == "__main__":
    main()
