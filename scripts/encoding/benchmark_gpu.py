"""Encode one audited trajectory from each dataset group on the local GPU."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from uuid import uuid4

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from scripts.common import DEFAULT_CONFIG, load_config, write_json
from scripts.dataset.archive_data import CHUNK_LENGTH, Shard, Trajectory, require


IMAGE_SIZE = 224
PATCH_GRID = IMAGE_SIZE // 14
FEATURE_GRID = 8
FEATURE_DIM = 384

# Resize, normalize, and pool the same way as the saved Encoding02 notebook.
PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


@torch.inference_mode()
def encode_trajectory(model, trajectory, batch_images):
    frame_count = trajectory.transition_count + 1
    camera_count = len(trajectory.cameras)
    image_count = frame_count * camera_count
    global_features = torch.empty((image_count, FEATURE_DIM), dtype=torch.float16)
    spatial_features = torch.empty(
        (image_count, FEATURE_GRID, FEATURE_GRID, FEATURE_DIM), dtype=torch.float16
    )
    for start in range(0, image_count, batch_images):
        stop = min(start + batch_images, image_count)
        images = []
        for index in range(start, stop):
            time, view = divmod(index, camera_count)
            member = trajectory.frame(time, trajectory.cameras[view], "rgb.png")
            with Image.open(BytesIO(trajectory.shard.read(member))) as image:
                images.append(PREPROCESS(image.convert("RGB")))

        batch = torch.stack(images).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            result = model.forward_features(batch)
        patches = result["x_norm_patchtokens"].transpose(1, 2).reshape(
            stop - start, FEATURE_DIM, PATCH_GRID, PATCH_GRID
        )
        spatial = F.adaptive_avg_pool2d(patches, (FEATURE_GRID, FEATURE_GRID))
        global_features[start:stop] = result["x_norm_clstoken"].half().cpu()
        spatial_features[start:stop] = spatial.permute(0, 2, 3, 1).half().cpu()

    metadata = trajectory.metadata
    return {
        "schema": "wam-0.1-dinov2-trajectory-v1",
        "encoder": "facebookresearch/dinov2_vits14",
        "feature_dtype": "float16",
        "camera_order": list(trajectory.cameras),
        "task": metadata.get("task"),
        "mode": trajectory.key.split("/", 1)[0],
        "seed": metadata.get("seed"),
        "transition_count": trajectory.transition_count,
        "frame_count": frame_count,
        "chunk_length": CHUNK_LENGTH,
        "level_1_chunk_count": trajectory.chunk_count,
        "global_features": global_features.reshape(frame_count, camera_count, FEATURE_DIM),
        "spatial_features": spatial_features.reshape(
            frame_count, camera_count, FEATURE_GRID, FEATURE_GRID, FEATURE_DIM
        ),
        "actions": torch.from_numpy(trajectory.actions).float(),
        "input_state": torch.from_numpy(trajectory.input_state).float(),
        "observation_state": torch.from_numpy(trajectory.observation_state).float(),
        "metadata": metadata,
    }


def save_and_verify(features, path, *, durable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = (
        path.with_suffix(".pt.partial") if durable
        else path.with_name(f".{path.name}.{uuid4().hex}.partial")
    )
    try:
        with temporary.open("wb") as handle:
            torch.save(features, handle)
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        saved = torch.load(temporary, map_location="cpu", weights_only=True)
        for name in ("global_features", "spatial_features", "actions", "input_state", "observation_state"):
            require(torch.isfinite(saved[name]).all() and torch.equal(saved[name], features[name]),
                    f"Invalid or changed tensor after saving: {path} ({name})")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config, root = load_config(args.config)
    benchmark = config["benchmark"]
    audit_path = root / "reports" / "dataset_audit.json"
    require(audit_path.is_file(), "Run 'bash run.sh audit' first.")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    require(audit["passed"] and audit["revision"] == config["dataset"]["revision"],
            "The audit must pass for the configured dataset revision.")
    require(torch.cuda.is_available(), "CUDA is unavailable. Run 'bash run.sh check'.")
    require(config["model"]["name"] == "dinov2_vits14", "Benchmark expects DINOv2 ViT-S/14.")
    batch_images = benchmark["batch_images"]
    require(isinstance(batch_images, int) and batch_images > 0, "batch_images must be a positive integer.")
    feature_root = Path(benchmark["feature_root"]).expanduser().resolve()
    c_drive = Path("/mnt/c")
    if feature_root.is_relative_to(c_drive):
        require(c_drive.is_mount(), "C: is not mounted at /mnt/c.")
    destination = feature_root / "benchmark"

    source = root / "third_party" / "dinov2"
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    torch.hub.set_dir(str(root / "models" / "torch_hub"))
    model = torch.hub.load(str(source), "dinov2_vits14", source="local", pretrained=True)
    model = model.eval().requires_grad_(False).cuda()
    print(f"GPU: {torch.cuda.get_device_name(0)} | Batch: {batch_images} images", flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        model.forward_features(torch.zeros(batch_images, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda"))
    torch.cuda.synchronize()

    report = {
        "passed": False,
        "revision": audit["revision"],
        "dinov2_source_commit": commit,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "batch_images": batch_images,
        "image_size": IMAGE_SIZE,
        "pooled_patch_grid": FEATURE_GRID,
        "samples": [],
    }
    report_path = destination / "benchmark_report.json"
    write_json(report_path, report)
    for name in benchmark["shards"]:
        key = audit["shards"][name]["sample_key"]
        print(f"Indexing {name} for {key}", flush=True)
        start = perf_counter()
        with Shard(root / "raw" / "shards" / name, only_key=key) as shard:
            trajectory = Trajectory(shard, key)
            index_seconds = perf_counter() - start
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            features = encode_trajectory(model, trajectory, batch_images)
            output = destination / "level_0" / f"{key}.pt"
            save_and_verify(features, output)
            elapsed = perf_counter() - start
            images = features["frame_count"] * len(trajectory.cameras)
            peak_mib = torch.cuda.max_memory_reserved() / 1024 ** 2
            report["samples"].append({
                "shard": name,
                "trajectory": key,
                "path": str(output),
                "transitions": trajectory.transition_count,
                "chunks": trajectory.chunk_count,
                "images": images,
                "index_seconds": round(index_seconds, 3),
                "encode_and_verify_seconds": round(elapsed, 3),
                "images_per_second": round(images / elapsed, 2),
                "peak_torch_reserved_mib": round(peak_mib, 1),
                "bytes": output.stat().st_size,
            })
            write_json(report_path, report)
            print(f"  {images} images | {images / elapsed:.1f} images/s | peak reserved {peak_mib:.0f} MiB")
            del features
    report["passed"] = True
    write_json(report_path, report)
    print("GPU BENCHMARK PASSED")
    print(f"Embeddings and report: {destination}")


if __name__ == "__main__":
    main()
