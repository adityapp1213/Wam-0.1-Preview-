#!/usr/bin/env bash

# Check config
if [ "$#" -eq 1 ] || [ "$#" -eq 2 ]; then
    config="$1"

    if [ -f "$config" ]; then
        echo "Benchmark config found : $config"
    else
        echo "Benchmark config not found : $config" >&2
        exit 2
    fi
else
    echo "Usage : bash runpod_training/benchmark.sh CONFIG [STEPS]" >&2
    exit 2
fi

# Check steps
steps="${2:-100}"

if [ "$steps" -gt 0 ] 2>/dev/null; then
    echo "Steps per level : $steps"
else
    echo "Steps must be a positive whole number" >&2
    exit 2
fi

run="benchmark-$(date +%Y%m%d-%H%M%S)"

# Time both levels
for level in 0 1; do
    echo "Benchmarking Level $level"

    if time python -u -m scripts.training.train_world_model \
        --config "$config" \
        --level "$level" \
        --steps "$steps" \
        --run "$run" \
        --require-cuda; then
        echo "Level $level benchmark passed"
    else
        echo "Level $level benchmark failed" >&2
        exit 1
    fi
done