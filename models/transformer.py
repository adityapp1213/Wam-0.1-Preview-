from torch import nn
from .adaptive_block import AdaptiveBlock


class TransformerBackbone(nn.Module):

    def __init__(self, hidden_dim=320, heads=5, depth=4, adaptive=False):

        super().__init__()

        #transformer
        self.adaptive = adaptive

        self.blocks = nn.ModuleList()

        for _ in range(depth):
            if adaptive :
                block = AdaptiveBlock(
                    hidden_dim = hidden_dim,
                    heads = heads
                )
            else:

                block = nn.TransformerEncoderLayer(
                    d_model = hidden_dim,
                    nhead = heads,
                    dim_feedforward = hidden_dim * 4,
                    dropout = 0.0,
                    activation = "gelu",
                    batch_first = True,
                    norm_first = True
                )

            self.blocks.append(block)


    def forward(self, tokens, action=None):

        if self.adaptive and action is None:
            raise ValueError(
                "Adaptive transformer requires an action embedding"
            )

        for block in self.blocks:

            if self.adaptive :
                tokens = block(tokens, action)

            else :
                tokens = block(tokens)

        return tokens

'''
results:
    Device : cuda

------------------------------
Hidden dimension : 320
Depth : 4
Adaptive : False
Input shape : torch.Size([8, 196, 320])
Output shape : torch.Size([8, 196, 320])
Parameters : 4931840
Gradients : True
Finite output : True

------------------------------
Hidden dimension : 512
Depth : 6
Adaptive : False
Input shape : torch.Size([8, 196, 512])
Output shape : torch.Size([8, 196, 512])
Parameters : 18914304
Gradients : True
Finite output : True

------------------------------
Hidden dimension : 384
Depth : 6
Adaptive : False
Input shape : torch.Size([8, 196, 384])
Output shape : torch.Size([8, 196, 384])
Parameters : 10646784
Gradients : True
Finite output : True

------------------------------
Hidden dimension : 512
Depth : 6
Adaptive : True
Input shape : torch.Size([8, 196, 512])
Output shape : torch.Size([8, 196, 512])
Parameters : 25205760
Gradients : True
Finite output : True
Action difference : 0.12742552161216736
Action gradient : 0.12867559492588043

------------------------------
Hidden dimension : 384
Depth : 6
Adaptive : True
Input shape : torch.Size([8, 196, 384])
Output shape : torch.Size([8, 196, 384])
Parameters : 14185728
Gradients : True
Finite output : True
Action difference : 0.09525153785943985
Action gradient : 0.08574431389570236

ALL TRANSFORMER BACKBONES PASSED

'''