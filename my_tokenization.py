import re
from collections import Counter
import torch


class Tokenization:
    def __init__(self, filepath, batch_size=32, max_seq_len=128):
        self.lines = []
        words = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                self.lines.append(line)
                words.extend(re.findall(r'\w+|[^\w\s]', line))
        counter = Counter(words)
        most_common = counter.most_common()
        self.word2index = {word: i + 1 for i, (word, _) in enumerate(most_common)}
        self.word2index['<pad>'] = 0
        self.word2index['<unk>'] = len(self.word2index)
        self.index2word = {v: k for k, v in self.word2index.items()}
        self.vocab_size = len(self.word2index)
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len

    def encode(self, text):
        words = re.findall(r'\w+|[^\w\s]', text)
        indexes = [self.word2index.get(word, self.word2index['<unk>']) for word in words]
        indexes = indexes[:self.max_seq_len]
        indexes += [0] * (self.max_seq_len - len(indexes))
        return torch.tensor(indexes)

    def decode(self, indexes):
        return ' '.join([self.index2word[index] for index in indexes if index != 0])

    def get_batches(self):
        samples = torch.stack([self.encode(line) for line in self.lines])
        indexes = list(range(len(samples)))
        for start_index in range(0, len(samples), self.batch_size):
            end_index = min(start_index + self.batch_size, len(samples))
            batch_indexes = indexes[start_index:end_index]
            batch_samples = samples[batch_indexes]
            if len(batch_samples) < self.batch_size:
                zeros = torch.zeros(self.batch_size - len(batch_samples), self.max_seq_len, dtype=torch.long)
                batch_samples = torch.cat([batch_samples, zeros], dim=0)
            yield batch_samples
