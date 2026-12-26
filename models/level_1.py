from .state_head import StateHead
import torch
from torch import nn

from .visual_projection import VisualProjection
from .action_chunk_encoder import ActionChunkEncoder
from .conditioning import Conditioning
from .transformer import TransformerBackbone
from .prediction_head import PredictionHead


class Level1(nn.Module):

    def __init__(self, stats, width=320, depth=4, heads=5, chunk_width=160, adaptive=False, state_head=False):
        super().__init__()

        self.level = 1

        #visual projection
        self.visual = VisualProjection(hidden_dim=width)

        #chunk encoder
        self.action = ActionChunkEncoder(hidden_dim=chunk_width, output_dim=width, heads=heads)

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

        
        self.register_buffer(
            "scale",
            torch.tensor([row["scale"] for row in rows])
        )

        self.state_head = StateHead(width) if state_head else None

    def forward(self, global_features, spatial_features, action_chunk, camera_ids, source_ids, return_state=False):
        spatial = spatial_features.flatten(2, 3)
        global_tokens = global_features.unsqueeze(2)
        #combine
        visual = torch.cat(
            [global_tokens, spatial],
            dim=2
        )
        #visual projection
        visual = self.visual(visual.float())
        mean = self.mean[source_ids].unsqueeze(1)
        scale = self.scale[source_ids].unsqueeze(1)
        action_chunk = (action_chunk - mean) / scale
        #macro action
        macro_action = self.action(action_chunk)
        tokens = self.conditioning(visual, macro_action, camera_ids, source_ids)

        # Transformer
        encoded = self.backbone(tokens, macro_action)

        # Prediction
        future_global, future_spatial = self.head(
            encoded,
            global_features,
            spatial_features
        )

        if return_state:
            if self.state_head is None:
                raise ValueError("State head disabled")
            return (future_global, future_spatial), self.state_head(encoded)
        return future_global, future_spatial
