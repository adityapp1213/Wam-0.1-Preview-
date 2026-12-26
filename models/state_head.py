from torch import nn


class StateHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 9))
        nn.init.normal_(self.readout[-1].weight, std=0.001)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, encoded):
        # Pool visual tokens
        return self.readout(encoded[:, :-1].mean(dim=1))
