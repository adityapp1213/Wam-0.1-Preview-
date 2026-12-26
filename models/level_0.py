import torch
from torch import nn

from .visual_projection import VisualProjection
from .action_encoder import ActionEncoder
from .conditioning import Conditioning
from .transformer import TransformerBackbone
from .prediction_head import PredictionHead


class Level0(nn.Module):

    def __init__(self, stats, width=320, depth=4, heads=5, adaptive=False):
        super().__init__()

        self.level = 0

        # visual projection
        self.visual = VisualProjection(hidden_dim=width)

        #action encoder
        self.action = ActionEncoder(hidden_dim=width)

        #conditioning
        self.conditioning = Conditioning(hidden_dim=width)

        #transformer
        self.backbone = TransformerBackbone(hidden_dim=width, heads=heads, depth=depth, adaptive=adaptive)

        #prediction head
        self.head = PredictionHead(hidden_dim=width)
        
        #controller 
        controllers = stats["controllers"]

        rows = [
            controllers["robosuite"],
            controllers["robosuite"],
            controllers["robocasa"]
        ]

        #mean
        self.register_buffer(
            "mean",
            torch.tensor([row["mean"] for row in rows])
        )

        #scale
        self.register_buffer(
            "scale",
            torch.tensor([row["scale"] for row in rows])
        )

    def forward(self, global_features, spatial_features,
                action, camera_ids, source_ids):

        spatial = spatial_features.flatten(2, 3)

        #global
        global_tokens = global_features.unsqueeze(2)

        #features combine
        visual = torch.cat(
            [global_tokens, spatial],
            dim=2
        )

        #projection
        visual = self.visual(visual.float())

        #normalize
        action = (
            action - self.mean[source_ids]
        ) / self.scale[source_ids]

        #encode action
        action = self.action(action)

        tokens = self.conditioning(
            visual,
            action,
            camera_ids,
            source_ids
        )

        encoded = self.backbone(tokens, action)

        #predict
        future_global, future_spatial = self.head(
            encoded,
            global_features,
            spatial_features
        )

        return future_global, future_spatial
