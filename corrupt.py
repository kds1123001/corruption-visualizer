import numpy as np
import torch

def bitflip(t, rate, bit_lo=0, bit_hi=31):
    arr = t.detach().numpy()
    flat_view = arr.view(np.uint32).reshape(-1)
    n = flat_view.size
    k = max(1, int(n * rate))
    idx = np.random.choice(n, k, replace=False)
    bits = np.random.randint(bit_lo, bit_hi + 1, size=k).astype(np.uint32)
    flat_view[idx] ^= (np.uint32(1) << bits)
    t.data.copy_(torch.from_numpy(arr))
    return k

def gaussian_noise(t, sigma):
    std = t.detach().std().item()
    if std == 0:
        std = 1e-3
    noise = torch.randn_like(t) * std * sigma
    t.data.add_(noise)
    return t.numel()

def prune_random(t, rate):
    mask = (torch.rand_like(t) >= rate).float()
    t.data.mul_(mask)
    return int((mask == 0).sum().item())

def prune_magnitude(t, rate):
    flat = t.detach().abs().flatten()
    n = flat.numel()
    k = max(1, int(n * rate))
    thresh = torch.topk(flat, k, largest=False).values.max()
    mask = (t.detach().abs() > thresh).float()
    t.data.mul_(mask)
    return k

CORRUPTORS = {
    "bitflip": lambda t, rate: bitflip(t, rate),
    "bitflip-catastrophic": lambda t, rate: bitflip(t, rate, bit_lo=23, bit_hi=30),
    "noise": lambda t, rate: gaussian_noise(t, rate),
    "prune-random": lambda t, rate: prune_random(t, rate),
    "prune-magnitude": lambda t, rate: prune_magnitude(t, rate),
}

def select_params(model, layer_filter):
    out = []
    for name, p in model.named_parameters():
        if layer_filter == "all":
            out.append((name, p))
        elif layer_filter in name:
            out.append((name, p))
    if not out:
        raise ValueError(f"no params match filter '{layer_filter}'")
    return out

def corrupt_step(model, mode, rate, layer_filter="all"):
    fn = CORRUPTORS[mode]
    params = select_params(model, layer_filter)
    total_hit = 0
    for name, p in params:
        total_hit += fn(p, rate)
    return total_hit
