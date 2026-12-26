import torch
from torch import nn


class AdaptiveConditioning(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        self.hidden_dim = hidden_dim

        #norm
        self.norm = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False
        )

        #modulation
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )

        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, action):

        normalized = self.norm(tokens)

        modulation = self.modulation(action)
        scale, shift = modulation.chunk(2, dim=-1)

        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)

        
        output = normalized * (1 + scale) + shift

        return output
    
    
''' 
resuls :
    Hidden dimension : 384
    Input shape : torch.Size([8, 196, 384])
    Action shape : torch.Size([8, 384])
    Output shape : torch.Size([8, 196, 384])
    Parameters : 295680
    Initialization : True
    Modulation gradient : True
    Finite output : True
    Action difference : 0.09405387938022614

        ADALN TEST PASSED
'''