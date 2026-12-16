from torch import nn


class TransformerBackbone(nn.Module):

    def __init__(self, hidden_dim=320, heads=5, depth=4):
        super().__init__()

        #transformer 
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=heads,
                    dim_feedforward=hidden_dim * 4,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True
                )
                for _ in range(depth)
            ]
        )

    def forward(self, tokens):

        encoded = self.blocks(tokens)

        return encoded