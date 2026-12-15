import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class VisualProjection(nn.Module):
    def __init__(self, input_dim = 384, hidden_dim = 320):
        super().__init__()
        
        self.projection = nn.Linear(input_dim, hidden_dim) # creates a linar trasformation;
        
    def forward(self, features):
        projected = self.projection(features) # applies the linear transformation to the input features
        
        return projected
    