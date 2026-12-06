import torch
import torch.nn as nn
from torchtyping import TensorType
import numpy as np

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layer_1 = nn.Linear(784,512)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.layer_2 = nn.Linear(512,10)
        self.sig = nn.Sigmoid()
        
        # Define the architecture here
    
    def forward(self, images: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)

        x1 = self.layer_1(images)
        act = self.act(x1)
        drop = self.drop(act)
        x2 = self.layer_2(drop)
        out = self.sig(x2)

        # print(out)
        return out
        # Return the model's prediction to 4 decimal places
