import torch
import torch.nn as nn

from blocks.ColumnLSTM import ColumnLSTM
from blocks.TemporalAttention import TemporalAttentionMLP


class ColumnLSTM_Attention_Model(nn.Module):
    def __init__(self, image_height=80, image_channels=3, hidden_size=36,
                 num_classes=3, num_layers=1, dropout=0.2,
                 attn_hidden=None, bidirectional=True):

        super().__init__()

        self.bidirectional = bidirectional  # <-- important

        # -------- Feature extractor --------
        self.feature_extractor = ColumnLSTM(
            image_height=image_height,
            image_channels=image_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional      # pass to ColumnLSTM
        )

        lstm_out_size = hidden_size * (2 if self.bidirectional else 1)  # <-- use self.bidirectional

        # -------- Strong Attention --------
        self.attention = TemporalAttentionMLP(
            hidden_size=lstm_out_size,
            attn_hidden=attn_hidden
        )

        # -------- Classifier --------
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_out_size, num_classes)


    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        features = self.feature_extractor(x)          # (B, W, H)
        context, attn_weights = self.attention(features)
        context = self.dropout(context)
        logits = self.classifier(context)

        return logits, attn_weights
