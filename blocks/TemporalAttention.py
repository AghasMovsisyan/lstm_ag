import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """
    Temporal (column-wise) attention mechanism.

    Computes attention weights over the sequence dimension (image width)
    and returns a weighted context vector.

    Input shape : (B, T, H)
    Output:
        context        : (B, H)
        attention_wts  : (B, T)
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, hidden_size)

        Returns:
            context: Tensor of shape (batch_size, hidden_size)
            weights: Tensor of shape (batch_size, seq_len)
        """
        # Attention scores
        scores = self.score(x)                  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)

        # Weighted sum
        context = torch.sum(weights * x, dim=1) # (B, H)

        return context, weights.squeeze(-1)
