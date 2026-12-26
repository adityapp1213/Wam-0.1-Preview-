# WAM-0.1 ^_^

WAM (World Action Model) is an experiment in learning robot dynamics using a hierarchical JEPA-based architecture.

The idea is to give a model an observation of its environment and a set of actions, and have it predict what happens next.

We built our own dataset using robosuite and RoboCasa, with over 300,000 transitions collected across 1,826 trajectories. Dataset: https://huggingface.co/datasets/atomctrl/wam-0.1

## How it works

We use DINOv2 to encode observations from three different camera angles. These embeddings are then used to train two world models.

**Level 0** takes a single action and predicts the next observation.

**Level 1** takes eight consecutive actions and predicts the observation at the end of that sequence.

Both models predict changes in the encoded representations. The original pair has 11.4 million trainable parameters. We scaled the pair to 32 million, then added a version with 41.8 million that uses the action to guide every transformer block.

<img width="3960" height="512" alt="image" src="https://github.com/user-attachments/assets/62b8da0c-cb67-48ef-bdfb-557e30d1adbb" />


## Repository

- `models/` contains the individual components of both world models.
- `training/` contains the losses, optimizer, sampler and checkpoint utilities.
- `scripts/` contains the training and evaluation scripts.
- `runpod_training/` contains the setup and benchmarking scripts.

The `encoding` branch contains the code used to process and encode the dataset.

## Dataset

The dataset is publicly available on Hugging Face.

- [Hugging Face](https://huggingface.co/datasets/atomctrl/wam-0.1)
- [Dataset documentation](https://www.atomctrl.com/research/wam-0-1-dataset)

## Progress

We've encoded and checked all 1,826 trajectories. Both levels passed short training runs on an RTX 4060, including saving and resuming from checkpoints.

We can now give more weight to parts of the scene that change and train the models to predict joint movement. Level 1 can also learn from eight Level 0 steps when they give a better prediction of the final observation.

Next we'll benchmark on RunPod, train all three versions and compare them on held-out trajectories.

This release is called Preview because we want to understand how well this approach scales before investing in larger datasets, better simulations and more compute.

## Running the checks

Use Linux or WSL with a CUDA-enabled PyTorch environment. Run the commands from the project root.

The embedding directory should contain the trajectory `.pt` files, `dataset_index.json`, `train_val_split.json` and `action_stats.json`. In `config.json`, set `encoding.output_dir` to that directory and `training.output_dir` to the checkpoint directory.

Check the embedding paths, dataset split and action statistics.

```bash
python3 runpod_training/preflight.py /path/to/embeddings
```

Run a short GPU benchmark for both levels.

```bash
bash runpod_training/benchmark.sh config.json 50
```

This runs 50 training steps per level and saves both checkpoints under one timestamped directory. The default is 100 steps per level.

## Author

Aditya Panigrahi  
[Atom Ctrl](https://atomctrl.com)
