import torch


def generate(model, start_string, tokenization, max_length=50, temperature=0.7):
    model.eval()
    input_ids = tokenization.encode(start_string).unsqueeze(0)
    generated = input_ids.clone()
    pad_token_id = tokenization.word2index['<pad>']
    with torch.no_grad():
        for step in range(max_length):
            key_padding_mask = (generated == pad_token_id)
            seq_len = generated.size(1)
            attn_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
            output = model(generated, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
            logits = output[:, -1, :]
            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1).item()
            else:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
            if next_token == pad_token_id:
                break
            generated = torch.cat([generated, torch.tensor([[next_token]])], dim=1)
    return tokenization.decode(generated[0].numpy())
