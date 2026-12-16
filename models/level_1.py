import torch
from torch import nn

from .visual_projection import VisualProjection
from .action_chunk_encoder import ActionChunkEncoder
from .conditioning import Conditioning
from .transformer import TransformerBackbone
from .prediction_head import PredictionHead


class Level1(nn.Module):

    def __init__(self, stats):
        super().__init__()

        self.level = 1

        #visual projection
        self.visual = VisualProjection()

        #chunk encoder
        self.action = ActionChunkEncoder()

        #conditioning
        self.conditioning = Conditioning()

        #transformer
        self.backbone = TransformerBackbone()

        #prediction head
        self.head = PredictionHead()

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

    def forward(self, global_features, spatial_features, action_chunk, camera_ids, source_ids):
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
        encoded = self.backbone(tokens)

        # Prediction
        future_global, future_spatial = self.head(
            encoded,
            global_features,
            spatial_features
        )

        return future_global, future_spatial
