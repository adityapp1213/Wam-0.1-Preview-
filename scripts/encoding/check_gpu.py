"""Download the official DINOv2 weights and run a small CUDA inference check."""

import argparse
from pathlib import Path
import subprocess

from scripts.common import DEFAULT_CONFIG, load_config, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config, root = load_config(args.config)

    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA. Check the WSL NVIDIA driver and interpreter.")

    source = root / "third_party" / "dinov2"
    if not (source / "hubconf.py").is_file():
        raise RuntimeError("DINOv2 source is missing. Run setup_env.sh first.")

    torch.hub.set_dir(str(root / "models" / "torch_hub"))
    print("PyTorch:", torch.__version__, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    model = torch.hub.load(
        str(source), config["model"]["name"], source="local", pretrained=True,
    ).eval().requires_grad_(False).cuda()

    batch = config["model"]["smoke_test_batch_size"]
    size = config["model"]["smoke_test_image_size"]
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model.forward_features(torch.zeros(batch, 3, size, size, device="cuda"))

    global_features = output["x_norm_clstoken"]
    patches = output["x_norm_patchtokens"]
    expected_patches = (size // 14) ** 2
    if global_features.shape != (batch, 384) or patches.shape != (batch, expected_patches, 384):
        raise RuntimeError(f"Unexpected feature shapes: {global_features.shape}, {patches.shape}")
    if not torch.isfinite(global_features).all() or not torch.isfinite(patches).all():
        raise RuntimeError("DINOv2 produced nonfinite features.")

    torch.cuda.synchronize()
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    report = {
        "passed": True,
        "model": config["model"]["name"],
        "source_commit": commit,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "global_shape": list(global_features.shape),
        "patch_shape": list(patches.shape),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "note": "Synthetic installation check only; encoding preprocessing is not configured yet.",
    }
    write_json(root / "reports" / "environment_check.json", report)
    print("Global features:", tuple(global_features.shape))
    print("Patch features:", tuple(patches.shape))
    print(f"Peak allocated GPU memory: {report['peak_allocated_mib']:.0f} MiB")
    print("DINOv2 GPU CHECK PASSED")


if __name__ == "__main__":
    main()
