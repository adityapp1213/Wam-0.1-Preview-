import torch
from torch import nn

class ActionChunkEncoder(nn.Module):
    def __init__(self, action_dim = 7, hidden_dim = 160,
                 output_dim = 320, chunk_size = 8, heads = 5):
        super().__init__()
        
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        
        #projectionn
        
        self.action = nn.Linear(action_dim, hidden_dim)
        
        #readout
        
        self.readout = nn.Parameter(
            torch.randn(1, 1, hidden_dim) * 0.02
        )
        #positional embedding
        
        self.position = nn.Parameter(
            
            torch.randn(1, chunk_size + 1, hidden_dim) * 0.02
            
        )
        
        #transformer
        
        self.encoder = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d_model = hidden_dim, #160 dim
                    nhead = heads, #5 attention heads
                    dim_feedforward = hidden_dim * 4, #640 internal feed forward width
                    dropout = 0.0,
                    activation = 'gelu',
                    batch_first = True,
                    norm_first = True
                )
                for _ in range(2)
            ]
        )
        
        #output projection
        
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )
        
    #feedforward
    
    def forward(self, actions):
        
        #shape
        if actions.ndim != 3 or actions.shape[1:] != (
            self.chunk_size, self.action_dim

        ) :
            raise ValueError("invalid shape for actions")
        
        batch_size = actions.shape[0]
        
        #action projection
        tokens = self.action(actions)
        
        #expand readout
        readout = self.readout.expand(batch_size, -1, -1)
        
        #combine readout and tokens
        tokens = torch.cat((readout, tokens), dim = 1)
        
        tokens = tokens + self.position
        
        
        # self attention
        encoded = self.encoder(tokens)
        
        summary = encoded[:, 0]
        
        return self.output(summary) #macro action
