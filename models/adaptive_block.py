from torch import nn

from .adaptive_conditioning import AdaptiveConditioning


class AdaptiveBlock(nn.Module):

    def __init__(self, hidden_dim, heads):
        super().__init__()

        self.norm1 = AdaptiveConditioning(hidden_dim)

        #self attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=heads,
            dropout=0.0,
            batch_first=True
        )
        self.norm2 = AdaptiveConditioning(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

    def forward(self, tokens, action):
        normalized = self.norm1(tokens, action)

        #attention
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False
        )
        tokens = tokens + attended
        normalized = self.norm2(tokens, action)
        features = self.ffn(normalized)

        #residual
        tokens = tokens + features

        return tokens
    
    
'''
Result:
Device : cuda

Hidden dimension : 512
Input shape : torch.Size([8, 196, 512])
Action shape : torch.Size([8, 512])
Output shape : torch.Size([8, 196, 512])
Parameters : 4200960
Gradients : True
Finite output : True
Action difference : 0.02528786100447178
Action gradient : 0.005883330479264259

Hidden dimension : 384
Input shape : torch.Size([8, 196, 384])
Action shape : torch.Size([8, 384])
Output shape : torch.Size([8, 196, 384])
Parameters : 2364288
Gradients : True
Finite output : True
Action difference : 0.018438167870044708
Action gradient : 0.005549292080104351

ADAPTIVE BLOCK PASSED

'''