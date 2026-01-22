import torch
import torch.nn as nn

class TemporalAttentionMLP(nn.Module):
    """
    Stronger Temporal Attention using MLP (non-linear scoring).

    Input : (B, T, H)
    Output:
        context : (B, H)
        weights : (B, T)
    """

    def __init__(self, hidden_size: int, attn_hidden: int = None):
        super().__init__()

        if attn_hidden is None:
            attn_hidden = hidden_size // 2  # good default

        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_size, attn_hidden),
            nn.ReLU(),
            nn.Linear(attn_hidden, 1)
        )


    def forward(self, x):
        # x: (B, T, H)
        scores = self.attn_mlp(x)              # (B, T, 1)
        weights = torch.softmax(scores, dim=1) # (B, T, 1)
        context = torch.sum(weights * x, dim=1)  # (B, H)

        return context, weights.squeeze(-1)    # (B, H), (B, T)
