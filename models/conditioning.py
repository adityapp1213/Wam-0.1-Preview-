import torch
from torch import nn

class Conditioning(nn.Module):
    def __init__(self, hidden_dim = 320, cameras = 6, sources = 3, tokens = 65):

        super().__init__()


        #cam
        self.camera = nn.Embedding(cameras, hidden_dim)
        self.source = nn.Embedding(sources, hidden_dim)

        #spatial pos
        self.position = nn.Parameter(
            torch.randn(1, 1, tokens, hidden_dim) * 0.02
        )

        #action conditioning
        self.condition = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, visual, action, camera_ids, source_ids):

        #identity
        camera = self.camera(camera_ids)
        source = self.source(source_ids)

        #visual context
        tokens = visual + camera[:, :, None, :] + self.position

        #action context
        context = source + self.condition(action)

        tokens = tokens + context[:, None, None, :]

        #flat view
        tokens = tokens.flatten(1, 2)

        action_token = action + source
        #combine
        tokens = torch.cat(
            [tokens, action_token[:, None, :]], dim = 1
        )

        return tokens
