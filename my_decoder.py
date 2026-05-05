import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim, num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.sequential = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        layer_norm_x = self.layer_norm1(x)
        multihead_attention_output, _ = self.multihead_attention(
            layer_norm_x, layer_norm_x, layer_norm_x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            attn_mask=attn_mask
        )
        x = x + self.dropout1(multihead_attention_output)
        layer_norm_x = self.layer_norm2(x)
        sequential_output = self.sequential(layer_norm_x)
        return x + self.dropout2(sequential_output)
