# WAM-0.1 Training ^_^

This branch contains the code for training two world models on embeddings. The `encoding` branch contains the code that creates those embeddings from the raw dataset.

Level 0 : takes the current observation and one 7D Panda action and predicts the next observation in feature space. 

Level 1 : uses a learned encoder for eight ordered actions and predicts the observation after the eighth action. 

## Guide

Run these commands from the project root on Linux or WSL, with a CUDA-enabled PyTorch environment active.

The embedding folder should contain the trajectory `.pt` files, `dataset_index.json`, `train_val_split.json`, and `action_stats.json`. In `config.json`, set `encoding.output_dir` to that folder and `training.output_dir` to where you want to save checkpoints.

Check the dataset before training:

```bash
python3 runpod_training/preflight.py /path/to/embeddings
```

Preflight checks that the listed embedding files exist, that every trajectory belongs to exactly one split, and that the index, split, and action statistics match.

Run a benchmark on both models:

```bash
bash runpod_training/benchmark.sh config.json 50
```

This runs 50 training steps per level and saves both checkpoints under one timestamped. Leave out `50` to use the default of 100 steps per level.

The models, trainer, and evaluator are in `scripts/training/`. 

The RunPod scripts are in `runpod_training/`.