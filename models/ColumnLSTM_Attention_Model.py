import torch
import torch.nn as nn

from blocks.ColumnLSTM import ColumnLSTM
from blocks.TemporalAttention import TemporalAttention


class ColumnLSTM_Attention_Model(nn.Module):
    """
    Column-wise LSTM with Temporal Attention for image-based classification.

    Pipeline:
        Input Image
            ↓
        ColumnLSTM (column-wise sequence modeling)
            ↓
        Temporal Attention (column importance weighting)
            ↓
        Fully Connected Classifier
    """

    def __init__(
        self,
        image_height: int = 80,
        image_channels: int = 3,
        hidden_size: int = 36,
        num_classes: int = 3,
        num_layers: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()

        self.feature_extractor = ColumnLSTM(
            image_height=image_height,
            image_channels=image_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        )

        self.attention = TemporalAttention(hidden_size=hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, C, H, W)

        Returns:
            logits: Tensor of shape (B, num_classes)
        """
        features = self.feature_extractor(x)        # (B, W, hidden)
        context, attn_weights = self.attention(features)
        context = self.dropout(context)
        logits = self.classifier(context)
        return logits


# --------------------------------------------------
# Usage example
# --------------------------------------------------
if __name__ == "__main__":
    model = ColumnLSTM_Attention_Model()
    image = torch.randn(8, 3, 80, 50)
    output = model(image)

    print("Output shape:", output.shape)
