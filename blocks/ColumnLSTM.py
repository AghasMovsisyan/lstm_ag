import torch
import torch.nn as nn

class ColumnLSTM(nn.Module):
    """
    Column-wise LSTM feature extractor for image-like inputs.

    Each image column is treated as a temporal step.
    Input shape  : (B, C, H, W)
    Output shape : (B, W, hidden_size)
    """

    def __init__(
        self,
        image_height: int,
        image_channels: int = 3,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()

        self.image_height = image_height
        self.image_channels = image_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=image_channels * image_height,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, channels, height, width)

        Returns:
            lstm_out: Tensor of shape (batch_size, width, hidden_size)
        """
        batch_size, channels, height, width = x.shape

        # Safety check (useful during experiments)
        if height != self.image_height or channels != self.image_channels:
            raise ValueError(
                f"Expected input shape (B, {self.image_channels}, {self.image_height}, W), "
                f"got (B, {channels}, {height}, W)"
            )

        # Reorder to column sequences
        x = x.permute(0, 3, 1, 2)                 # (B, W, C, H)
        x = x.reshape(batch_size, width, -1)     # (B, W, C*H)

        lstm_out, _ = self.lstm(x)
        return lstm_out
