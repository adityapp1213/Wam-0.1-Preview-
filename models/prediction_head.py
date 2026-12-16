import torch
from torch import nn

class PredictionHead(nn.Module):
    def __init__(self, hidden_dim = 320, output_dim = 384):
        super().__init__()
        
        #output projection
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )
        
        #weight init
        nn.init.normal_(self.readout[-1].weight, std = 0.001)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, tokens, global_features, spatial_features):

        batch_size, views, dim = global_features.shape
        visual = tokens[:, :-1]

        #predicting change
        delta = self.readout(visual)

        delta = delta.reshape(batch_size, views, 65, dim)

        global_delta = delta[:, :, 0]

        spatial_delta = delta[:, :, 1:].reshape_as(
            spatial_features
        )

        future_global = global_features.float() + global_delta
        future_spatial = spatial_features.float() + spatial_delta


        return future_global, future_spatial
