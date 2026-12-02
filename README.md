# Local WAM-0.1 encoding setup

This directory is used to install Dino v2 and use our existing dataset to encode them for both of our level 0 and level 1 models. 

## Shape

```text
local_encoding/
├── config.json                  
├── requirements.txt             # dependencies
├── setup_env.sh                 # Cuda environment with Dinov2 source
├── run.sh                       
├── scripts/
│   ├── common.py                # Shared configurations
│   ├── dataset/
│   │   ├── archive_data.py      
│   │   ├── download_dataset.py  
│   │   ├── verify_dataset.py    
│   │   ├── audit_dataset.py     
│   │   └── split_dataset.py     
│   ├── encoding/
│   │   ├── check_gpu.py         # Load Dinov2 on the GPU (Rtx 4060)
│   │   ├── benchmark_gpu.py     
│   │   └── encode_dataset.py    # Encode the full dataset
│   └── training/
│       ├── training_data.py     # Reading batches from the embeddings
│       ├── check_loaders.py     
│       ├── action_stats.py      
│       ├── world_models.py      # Predictors and the action-chunk encoder
│       ├── train_world_model.py # Train
│       └── evaluate_world_model.py
└── tests/
    └── test_integrity.py        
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


## Benchmark

`bash run.sh audit` reads the archives directly and checks the 7D actions, state continuity, synchronized RGB and depth endpoints, and every Level 1 chunk. The state at time `t+8` corresponds to the observation saved at transition `t+7`. RoboCasa's continuous frames are checked against its Level 0 endpoint branches too. The report is saved to `~/wam-0.1/reports/dataset_audit.json`. A complete audit should report 1,826 trajectories, 300,029 transitions, and 36,699 chunks.

`bash run.sh benchmark` uses the audit to select one normal Lift, one random Lift, and one RoboCasa trajectory. It runs frozen DINOv2 in batches of 32 images, reloads the saved tensors for verification, and reports the measured throughput and peak PyTorch GPU memory. The report measures indexing separately from decoding, inference, saving, and readback. Both feature types are FP16, with shapes `[T+1, 3, 384]` and `[T+1, 3, 8, 8, 384]`. Chunk inputs and targets reuse the same feature sequence at `t` and `t+8`.

The three benchmark embedding files and `benchmark_report.json` are saved to `C:\Users\adity\wam-0.1-features\benchmark`. Edit `benchmark.feature_root` in `config.json` to change their location.

## References

- [WAM-0.1 dataset](https://huggingface.co/datasets/atomctrl/wam-0.1)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [PyTorch CUDA package pairs](https://pytorch.org/get-started/previous-versions/)
- [Hugging Face downloads](https://huggingface.co/docs/huggingface_hub/guides/download)



