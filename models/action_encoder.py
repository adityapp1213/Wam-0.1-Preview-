from torch import nn

class ActionEncoder(nn.Module):
    def __init__(self, action_dim = 7, hidden_dim = 320):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
    def forward(self, actions):
        
        encoded = self.encoder(actions)
        
        return encoded
    

        