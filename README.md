# Local WAM-0.1 encoding setup

Open this folder in VS Code using WSL. The project prepares and verifies the dataset, encodes DINOv2 features, and trains the two world models.

## Files

```text
local_encoding/
├── config.json                  # Dataset revision, all 21 shard names, work directory
├── requirements.txt             # Non-PyTorch Python dependencies
├── setup_env.sh                 # Isolated CUDA Python environment and DINOv2 source
├── run.sh                       # Run any stage without activating Python manually
├── scripts/
│   ├── common.py                # Shared configuration and file-integrity helpers
│   ├── dataset/
│   │   ├── archive_data.py      # Read both formats from the TAR archives
│   │   ├── download_dataset.py  # Download the pinned 21 shards
│   │   ├── verify_dataset.py    # Verify archive sizes and checksums
│   │   ├── audit_dataset.py     # Check both levels against the stored data
│   │   └── split_dataset.py     # Create the shared trajectory split
│   ├── encoding/
│   │   ├── check_gpu.py         # Load and test DINOv2 on the GPU
│   │   ├── benchmark_gpu.py     # Benchmark three trajectories
│   │   └── encode_dataset.py    # Encode the full dataset with resume support
│   └── training/
│       ├── training_data.py     # Read aligned batches from the embeddings
│       ├── check_loaders.py     # Check coverage, alignment, and GPU batches
│       ├── action_stats.py      # Audit actions and fit controller scales
│       ├── world_models.py      # Both predictors and the action-chunk encoder
│       ├── train_world_model.py # Train and resume either level
│       └── evaluate_world_model.py
└── tests/
    └── test_integrity.py        # Offline integrity checks
```

## Run order

From this folder's WSL terminal:

```bash
bash run.sh setup
bash run.sh check
bash run.sh download
bash run.sh verify
bash run.sh audit
bash run.sh benchmark
bash run.sh encode
bash run.sh split
bash run.sh check-loaders
```

Run one stage at a time and stop if it fails. The launcher automatically selects the project's environment. For debugging in VS Code, select `/home/aditya/wam-0.1/.venv-encode/bin/python` as the Python interpreter. Start scripts as modules from `local_encoding`, for example `python -m scripts.training.check_loaders`.

For a download-size preview, run `bash run.sh plan`. If the download is interrupted, rerun `bash run.sh download`. Hugging Face reuses completed files and available partial download data. Only run one downloader at a time. No login is needed for the public dataset; optional `hf auth login` can provide authenticated access without putting a token in source code.

The full hash check reads every archive and takes longer than checking sizes. It does not extract or modify the data. Size checks alone cannot detect equal-length corruption. A matching remote SHA-256 checks the archive bytes; trajectory layout, continuity, camera pairing, and Level 0/1 alignment still need a separate audit before encoding.

## Audit and GPU benchmark

`bash run.sh audit` reads the archives directly and checks the 7D actions, state continuity, synchronized RGB and depth endpoints, and every Level 1 chunk. The state at time `t+8` corresponds to the observation saved at transition `t+7`. RoboCasa's continuous frames are checked against its Level 0 endpoint branches too. The report is saved to `~/wam-0.1/reports/dataset_audit.json`. A complete audit should report 1,826 trajectories, 300,029 transitions, and 36,699 chunks.

`bash run.sh benchmark` uses the audit to select one normal Lift, one random Lift, and one RoboCasa trajectory. It runs frozen DINOv2 in batches of 32 images, reloads the saved tensors for verification, and reports the measured throughput and peak PyTorch GPU memory. The report measures indexing separately from decoding, inference, saving, and readback. Both feature types are FP16, with shapes `[T+1, 3, 384]` and `[T+1, 3, 8, 8, 384]`. Chunk inputs and targets reuse the same feature sequence at `t` and `t+8`.

The three benchmark embedding files and `benchmark_report.json` are saved to `C:\Users\adity\wam-0.1-features\benchmark`. Edit `benchmark.feature_root` in `config.json` to change their location.

## Full encoding

Run `bash run.sh encode` to start or resume. The encoder reads each verified TAR in place, uses batches of 32 images, and writes each verified trajectory to `C:\Users\adity\wam-0.1-features\dinov2_vits14`. Change `encoding.output_dir` in `config.json` to use another destination.

- `level_0/` contains one FP16 embedding file per trajectory, along with camera order, actions, and state arrays. Each trajectory with `T` actions contains `T+1` sets of features.
- `encoding_progress.json` reports counts for the current run.
- `checkpoints/` tracks saved trajectories. Resume checks the recorded file size and modification time. A missing or changed output is re-encoded.
- `encoder_config.json` records the source revision, checkpoint checksum, package versions, and preprocessing.
- `dataset_index.json` is written after all counts match the audit. Its Level 1 entries use the same embeddings at `t` and `t+8` with the actions from `t` through `t+7`.

Each trajectory is written to a temporary file and loaded back for validation before the final filename and checkpoint are published. You can stop a foreground run with Ctrl+C. On restart, the last trajectory may be recomputed if the interruption happened before its checkpoint was saved.

## Training data

Run `bash run.sh split` and `bash run.sh check-loaders` with the completed embeddings on C:. Split creation writes `train_val_split.json` beside `dataset_index.json` and uses seed 42 with an approximately 10% validation target. It reserves at least one trajectory from each core task and mode for validation. RoboCasa validation holds out entire tasks.

`scripts/training/training_data.py` loads the single action and next latent for Level 0 and the ordered eight actions and future subgoal latent for Level 1. It keeps all three cameras in each sample and groups batches by trajectory for disk locality. The loader check verifies split coverage, compares Level 1 examples against consecutive Level 0 samples, and sends batches from both splits to the GPU when CUDA is available.

## World model training

Both predictors use attention across the three cameras and preserve their identities and the trajectory source. Level 0 predicts the next DINOv2 state and trains on rollouts of up to three steps. Level 1 uses a temporal Transformer to encode eight ordered actions and predicts the state after the eighth. They share the frozen DINOv2 feature space. The trainer reads the encoded dataset directly.

Run this once after creating or changing the split. The script checks the seven action fields across the full dataset and fits separate RoboSuite and RoboCasa action scales using training trajectories.

```bash
bash run.sh action-stats
```

These commands run a short training and validation check. Use a new run name for each fresh experiment.

```bash
bash run.sh train --level 0 --steps 4 --run local-smoke --require-cuda
bash run.sh train --level 1 --steps 4 --run local-smoke --require-cuda
bash run.sh evaluate --level 0 --run local-smoke --batches-per-source 2
bash run.sh evaluate --level 1 --run local-smoke --batches-per-source 2 --compare-rollout
```

To resume, use the same run name and options with `--resume` and a higher total `--steps`. Checkpoints record the model, optimizer, and next batch. `--checkpoint-every` sets the save interval, and `--max-seconds` allows a run to stop and save at a training time limit. Set output and batch size under `training` in `config.json`. Training results default to `C:\Users\adity\wam-0.1-features\training`.

Full evaluation reports mean global plus spatial MSE overall and by source and task. Shuffled and reversed-action scores use the same subset as their corresponding correct-action scores. Level 1 can also compare its direct prediction with eight chained Level 0 steps. Train a separate comparison model using `train --action-free` and include it with `evaluate --compare-action-free`. Omit `--batches-per-source` to evaluate the full validation split.

## Storage

The default Linux work root is `~/wam-0.1`, separate from this code folder:

```text
~/wam-0.1/
├── .venv-encode/
├── third_party/dinov2/
├── models/torch_hub/
├── raw/shards/                  # All 21 original archives, both levels included
├── features/                    # Reserved for the future encoding run
├── reports/                     # Configured dataset manifest, versions, check results
└── logs/
```

Keep the archives on disk. The scripts never try to put the full dataset in RAM or extract every archive. Changing `work_root` in `config.json` changes generated storage. Setup does not delete existing data or update an existing DINOv2 checkout.

## Model and reproducibility

The model is frozen `dinov2_vits14` with the official pretrained weights. The source commit and installed package versions are saved under `reports/`. No xFormers package or separate CUDA toolkit is required for this smoke test. The NVIDIA Windows driver must expose CUDA to WSL.

The smoke test uses four synthetic 224×224 images and returns 256 patch tokens per image. The benchmark follows the saved Encoding02 notebook with 224×224 RGB resizing, ImageNet normalization, the CLS token, and 8×8 average pooling of the patch grid.

## Offline checks

```bash
python -m unittest discover -s tests -v
```

## Official references

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [PyTorch CUDA package pairs](https://pytorch.org/get-started/previous-versions/)
- [Hugging Face downloads](https://huggingface.co/docs/huggingface_hub/guides/download)
- [WAM-0.1 dataset](https://huggingface.co/datasets/atomctrl/wam-0.1)
# Wam-0.1-Preview-
