"""Two action-conditioned predictors in the frozen DINOv2 feature space."""

import torch
from torch import nn

from .action_stats import CONTROLLERS
from .training_data import CAMERAS, CHUNK_LENGTH, SOURCES


FEATURE_DIM = 384
GRID = 8


def transformer(width, depth, heads):
    return nn.Sequential(*[
        nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=width * 4, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        for _ in range(depth)
    ])


class ActionChunkEncoder(nn.Module):
    """Learn a macro-action from an ordered sequence of eight primitive actions."""

    def __init__(self, width, heads, output_width):
        super().__init__()
        self.action = nn.Linear(7, width)
        self.readout = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, CHUNK_LENGTH + 1, width) * 0.02)
        self.encoder = transformer(width, depth=2, heads=heads)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output_width))

    def forward(self, actions):
        if actions.shape[1:] != (CHUNK_LENGTH, 7):
            raise ValueError("Expected an ordered action chunk of shape [batch, 8, 7].")
        tokens = torch.cat((self.readout.expand(len(actions), -1, -1), self.action(actions)), dim=1)
        return self.output(self.encoder(tokens + self.position)[:, 0])


class WorldModel(nn.Module):
    def __init__(self, level, settings, action_stats, action_free=False):
        super().__init__()
        if level not in (0, 1):
            raise ValueError("Use Level 0 or Level 1.")
        self.level = level
        width = settings["width"]
        stats = action_stats["controllers"]
        self.register_buffer("action_mean", torch.tensor([stats[name]["mean"] for name in CONTROLLERS]))
        self.register_buffer("action_scale", torch.tensor([stats[name]["scale"] for name in CONTROLLERS]))
        self.register_buffer("controller_ids", torch.tensor([0, 0, 1]))

        self.visual = nn.Linear(FEATURE_DIM, width)
        self.camera = nn.Embedding(len(CAMERAS), width)
        self.source = nn.Embedding(len(SOURCES), width)
        self.position = nn.Parameter(torch.randn(1, 1, GRID * GRID + 1, width) * 0.02)
        if action_free:
            self.action_encoder = None
            self.action_token = nn.Parameter(torch.zeros(1, width))
        elif level == 0:
            self.action_encoder = nn.Sequential(nn.Linear(7, width), nn.GELU(), nn.Linear(width, width))
        else:
            self.action_encoder = ActionChunkEncoder(settings["chunk_width"], settings["heads"], width)

        self.condition = nn.Linear(width, width)
        self.attention = transformer(width, settings["depth"], settings["heads"])
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, FEATURE_DIM))
        nn.init.normal_(self.readout[-1].weight, std=0.001)
        nn.init.zeros_(self.readout[-1].bias)

    def action_code(self, actions, source_ids):
        if self.action_encoder is None:
            return self.action_token.expand(len(actions), -1)
        controller = self.controller_ids[source_ids]
        mean, scale = self.action_mean[controller], self.action_scale[controller]
        if self.level == 1:
            mean, scale = mean[:, None], scale[:, None]
        return self.action_encoder((actions - mean) / scale)

    def forward(self, global_features, spatial_features, actions, camera_ids, source_ids):
        batch, views, dim = global_features.shape
        visual = torch.cat((global_features[:, :, None], spatial_features.flatten(2, 3)), dim=2)
        source = self.source(source_ids)
        code = self.action_code(actions, source_ids)
        tokens = self.visual(visual.float()) + self.camera(camera_ids)[:, :, None] + self.position
        tokens = tokens + (source + self.condition(code))[:, None, None]
        # The action and source also enter attention as a separate token.
        tokens = torch.cat((tokens.flatten(1, 2), (code + source)[:, None]), dim=1)
        state = self.attention(tokens)[:, :-1]
        delta = self.readout(state).reshape(batch, views, GRID * GRID + 1, dim)
        return (
            global_features.float() + delta[:, :, 0],
            spatial_features.float() + delta[:, :, 1:].reshape_as(spatial_features),
        )


def prediction_error(prediction, target):
    """Per-example loss with equal weight for global and spatial feature errors."""
    return sum(
        (pred.float() - truth.float()).square().flatten(1).mean(1)
        for pred, truth in zip(prediction, target)
    )
