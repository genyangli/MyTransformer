import torch
import torch.nn as nn
import torch.optim as optim


def train(model, tokenization, epochs=50, lr=0.001):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        for i, batch in enumerate(tokenization.get_batches()):
            input_sequence = batch[:, :-1]
            target_sequence = batch[:, 1:]
            key_padding_mask = (input_sequence == 0)
            seq_len = input_sequence.size(1)
            attn_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool),diagonal=1)
            output = model(input_sequence, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            loss = criterion(output.reshape(-1, tokenization.vocab_size), target_sequence.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
            print(f"Epoch {epoch + 1}, Batch {i}, Loss: {loss.item():.4f}")
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")
        if epochs == epoch + 1:
            torch.save(model.state_dict(), f"transformer_pg1184.pt")
