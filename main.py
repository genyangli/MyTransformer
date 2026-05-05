import torch
from my_tokenization import Tokenization
from my_transformer import Transformer
from my_training import train
from my_generation import generate


def main():
    tokenization = Tokenization("data.txt")
    # tokenization = Tokenization("pg1184.txt")
    model = Transformer(tokenization.vocab_size)
    train(model, tokenization)
    model.load_state_dict(torch.load("transformer_pg1184.pt"))
    text = generate(model, "The official added, “We’ve had multiple", tokenization, max_length=128, temperature=0.7)
    print("Generated:", text)


if __name__ == "__main__":
    main()
