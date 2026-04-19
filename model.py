import torch
import torch.nn as nn

class DigitClassifier(nn.Module):
    def __init__(self):
        super(DigitClassifier, self).__init__()

        # Flatten the 28x28 image into a list of 784 numbers
        self.flatten = nn.Flatten()

        # Three layers: input → hidden → hidden → output
        self.layers = nn.Sequential(
            nn.Linear(784, 256),   # 784 pixels in, 256 neurons out
            nn.ReLU(),             # activation: "fire only if signal is positive"
            nn.Dropout(0.2),       # randomly switch off 20% of neurons (prevents overfitting)
            nn.Linear(256, 128),   # 256 in, 128 out
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)     # 128 in, 10 out (one score per digit 0–9)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.layers(x)