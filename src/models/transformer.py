import torch.nn as nn


class MidiTransformer(nn.Module):
    def __init__(self, input_size=128, hidden_size=512, num_layers=6):
        super().__init__()
        self.embed = nn.Linear(input_size, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=8,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        x = self.embed(x)
        x = x.permute(1, 0, 2)
        out = self.transformer(x)
        out = self.fc(out[-1])
        return out
