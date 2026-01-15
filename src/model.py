import torch
import torch.nn as nn

class BodyFatPredictor(nn.Module):
    def __init__(self, input_dim):
        super(BodyFatPredictor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128), # forces the layer output have mean of 0 and std of 1
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1) # Possivelmente alterar issod aqui para mais para conseguir prever também qual parte do corpo que possui maior quantidade de percentual de gordura
        )
    
    def forward(self, x):
        return self.model(x)