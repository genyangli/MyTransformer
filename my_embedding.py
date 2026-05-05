import math
import torch.nn as nn


class Embedding(nn.Module):
    def __init__(self, vocab_size, embed_dim=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.embedding(x)
        x = x * math.sqrt(self.embedding.embedding_dim)
        return self.dropout(x)
