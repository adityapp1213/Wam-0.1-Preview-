import random
import math

from collections import deque
from torch.utils.data import Sampler


class MultiTrajectorySampler(Sampler):

    def __init__(self, dataset, batch_size=32,
                 pool_size=16, seed=42, drop_last=False):

        self.dataset = dataset
        self.batch_size = batch_size
        self.pool_size = pool_size

        self.seed = seed
        self.drop_last = drop_last

        self.epoch = 0
        self.start_batch = 0

        if batch_size < 1:
            raise ValueError("Invalid batch size")

        if pool_size < 1:
            raise ValueError("Invalid pool size")

        self.offsets = dataset.offsets

        self.trajectories = [
            i for i in range(len(dataset.rows))
            if self.offsets[i + 1] > self.offsets[i]
        ]

    def set_epoch(self, epoch, start_batch=0):

        if epoch < 0 or start_batch < 0:
            raise ValueError("Invalid epoch or batch")

        self.epoch = epoch
        self.start_batch = start_batch

    def __len__(self):

        samples = len(self.dataset)

        if self.drop_last:
            batches = samples // self.batch_size
        else:
            batches = math.ceil(samples / self.batch_size)

        return max(0, batches - self.start_batch)

    def __iter__(self):

        
        rng = random.Random(self.seed + self.epoch)

        trajectories = self.trajectories.copy()

        rng.shuffle(trajectories)

        
        pool = deque()

        def add_trajectory():

            if not trajectories:
                return

            trajectory = trajectories.pop()

            start = self.offsets[trajectory]
            end = self.offsets[trajectory + 1]

            indices = list(range(start, end))

            rng.shuffle(indices)

            pool.append(indices)

        #init pool
        for _ in range(self.pool_size):
            add_trajectory()

        batch = []
        batch_number = 0

        while pool:

            indices = pool.popleft()
            sample = indices.pop()
            batch.append(sample)

            #pool updat
            if indices:
                pool.append(indices)
            else:
                add_trajectory()

            #whole batch
            if len(batch) == self.batch_size:

                if batch_number >= self.start_batch:
                    yield batch

                batch_number += 1
                batch = []

        if batch and not self.drop_last:

            if batch_number >= self.start_batch:
                yield batch
                
                
                
# Testing Level 0
# Samples : 270554
# Batches : 8455
# Total samples : 270554
# Unique samples : 270554
# First batch trajectories : 16
# Reproducibility : Passed
# Epoch shuffle : Passed
# Resume test : Passed
# input_global (32, 3, 384)
# input_spatial (32, 3, 8, 8, 384)
# action (32, 7)
# target_global (32, 3, 384)
# target_spatial (32, 3, 8, 8, 384)
# camera_ids (32, 3)
# source_id (32,)
# rollout_actions (32, 2, 7)
# rollout_global (32, 2, 3, 384)
# rollout_spatial (32, 2, 3, 8, 8, 384)
# rollout_valid (32, 2)
# LEVEL 0 PASSED

# Testing Level 1
# Samples : 33101
# Batches : 1035
# Total samples : 33101
# Unique samples : 33101
# First batch trajectories : 16
# Reproducibility : Passed
# Epoch shuffle : Passed
# Resume test : Passed
# start_global (32, 3, 384)
# start_spatial (32, 3, 8, 8, 384)
# action_chunk (32, 8, 7)
# target_global (32, 3, 384)
# target_spatial (32, 3, 8, 8, 384)
# camera_ids (32, 3)
# source_id (32,)
# LEVEL 1 PASSED

# ALL SAMPLER TESTS PASSED