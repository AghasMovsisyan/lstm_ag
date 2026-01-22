import torch
import torch.nn as nn


class ColumnLSTM(nn.Module):
    """
    Column-wise (Bi)LSTM feature extractor for image-like inputs.

    Each image column is treated as a temporal step.

    Input shape  : (B, C, H, W)
    Output shape : (B, W, hidden_size * num_directions)
    """

    def __init__(
        self,
        image_height: int,
        image_channels: int = 3,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = True
    ):
        super().__init__()

        self.image_height = image_height
        self.image_channels = image_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.input_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=image_channels * image_height,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )

        lstm_out_size = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(lstm_out_size)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, C, H, W)

        Returns:
            lstm_out: (B, W, hidden_size * num_directions)
        """
        batch_size, channels, height, width = x.shape

        if height != self.image_height or channels != self.image_channels:
            raise ValueError(
                f"Expected input shape (B, {self.image_channels}, {self.image_height}, W), "
                f"got (B, {channels}, {height}, W)"
            )

        # ---- Columns as sequence ----
        x = x.permute(0, 3, 1, 2)             # (B, W, C, H)
        x = x.reshape(batch_size, width, -1) # (B, W, C*H)

        x = self.input_dropout(x)

        lstm_out, _ = self.lstm(x)            # (B, W, H*D)
        lstm_out = self.norm(lstm_out)

        return lstm_out
