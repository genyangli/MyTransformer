import torch.nn as nn
from my_embedding import Embedding
from my_positional_encoding import PositionalEncoding
from my_decoder import Decoder


class Transformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=512, num_heads=8, num_modules=4, dropout=0.1):
        super().__init__()
        self.embedding = Embedding(vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.module_list = nn.ModuleList([
            Decoder(embed_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_modules)
        ])
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for module in self.module_list:
            x = module(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        x = self.layer_norm(x)
        return self.linear(x)
