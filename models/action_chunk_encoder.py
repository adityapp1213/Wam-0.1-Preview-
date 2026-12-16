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
            torch.randn(1, , hidden_dim) * 0.02
        )
        #positional embedding
        
        self.postion = nn.Parameter(
            
            torch.randn(1, chunk_size + 1, hidden_dim) * 0.02
            
        )
        
    