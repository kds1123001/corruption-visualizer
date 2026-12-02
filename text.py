#homer let the barts out
import os
import urllib.request
import numpy as np
import torch
import torch.nn as nn

CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" #if you have tiny shakesphere already installed i wouldn't care less

def fetch_corpus(cache_path, max_chars=200000):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()[:max_chars]
    urllib.request.urlretrieve(CORPUS_URL, cache_path)
    with open(cache_path, "r", encoding="utf-8") as f:
        return f.read()[:max_chars]

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, n_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, state=None):
        e = self.embed(x)
        out, state = self.lstm(e, state)
        return self.fc(out), state

def build_vocab(text):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return stoi, itos

def encode(text, stoi):
    return torch.tensor([stoi[c] for c in text], dtype=torch.long)

def get_batches(data, batch_size, seq_len):
    n = (len(data) - 1) // (batch_size * seq_len)
    n = max(n, 1)
    for i in range(n):
        xs, ys = [], []
        for b in range(batch_size):
            start = np.random.randint(0, len(data) - seq_len - 1)
            xs.append(data[start:start + seq_len])
            ys.append(data[start + 1:start + seq_len + 1])
        yield torch.stack(xs), torch.stack(ys)

def train_charlstm(cache_path, epochs=3, steps_per_epoch=60, batch_size=32, seq_len=64, lr=2e-3, seed=0, quiet=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    text = fetch_corpus(cache_path)
    stoi, itos = build_vocab(text)
    data = encode(text, stoi)
    model = CharLSTM(len(stoi))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        tot_loss, n_steps = 0.0, 0
        for x, y in get_batches(data, batch_size, seq_len):
            if n_steps >= steps_per_epoch:
                break
            opt.zero_grad()
            logits, _ = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            n_steps += 1
        if not quiet:
            print(f"epoch {ep+1}/{epochs} loss {tot_loss/max(n_steps,1):.4f}")
    model.eval()
    return model, stoi, itos

@torch.no_grad()
def generate(model, stoi, itos, prompt, n_chars=120, temperature=0.8):
    model.eval()
    idx = [stoi.get(c, 0) for c in prompt]
    x = torch.tensor(idx, dtype=torch.long).unsqueeze(0)
    logits, state = model(x)
    out_chars = list(prompt)
    last = x[:, -1:]
    for _ in range(n_chars):
        logits, state = model(last, state)
        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
        if torch.isnan(probs).any() or probs.sum().item() == 0:
            next_id = np.random.randint(0, len(itos))
        else:
            next_id = torch.multinomial(probs, 1).item()
        out_chars.append(itos.get(next_id, "?"))
        last = torch.tensor([[next_id]], dtype=torch.long)
    return "".join(out_chars)
