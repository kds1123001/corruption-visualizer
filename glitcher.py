import argparse
import copy
import os
import sys
import tempfile
import time
import torch
import numpy as np
from corrupt import corrupt_step, select_params
from vision import TinyCNN, train_tinycnn, make_shape, CLASSES
from text import train_charlstm, generate


def run_image(args):
    import matplotlib
    if args.save_gif:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = train_tinycnn(epochs=args.train_epochs, seed=args.seed)
    baseline_state = copy.deepcopy(model.state_dict())
    torch.manual_seed(args.seed + 1)
    np.random.seed(args.seed + 1)

    test_img_np = make_shape(args.class_idx)
    x = torch.tensor(test_img_np).unsqueeze(0).unsqueeze(0)

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(9, 4.2))
    im_artist = ax_img.imshow(test_img_np, cmap="gray", vmin=0, vmax=1)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    bars = ax_bar.bar(CLASSES, [0] * len(CLASSES), color="steelblue")
    ax_bar.set_ylim(0, 1)
    ax_bar.set_ylabel("softmax prob")
    title = fig.suptitle("")

    frames = []
    if not args.reset_each_step:
        model.load_state_dict(baseline_state)

    for step in range(args.steps):
        if args.reset_each_step:
            model.load_state_dict(baseline_state)
            rate = (step + 1) / args.steps * args.max_rate
        else:
            rate = args.rate

        hit = corrupt_step(model, args.corrupt, rate, args.layer)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

        if np.isnan(probs).any() or np.isinf(probs).any():
            probs = np.zeros(len(CLASSES))
            pred = "NaN (collapsed)"
            entropy = float("inf")
        else:
            pred = CLASSES[int(np.argmax(probs))]
            entropy = float(-(probs * np.log(probs + 1e-9)).sum())

        for b, p in zip(bars, probs):
            b.set_height(p)

        cum_rate = rate if args.reset_each_step else rate * (step + 1)
        title.set_text(
            f"step {step+1}/{args.steps} | {args.corrupt} rate={rate:.4f} | "
            f"pred={pred} | entropy={entropy:.2f} | params hit={hit}"
        )
        plt.pause(0.001)

        if args.save_gif:
            fname = os.path.join(tempfile.gettempdir(), f"glitch_frame_{step:04d}.png")
            fig.savefig(fname, dpi=100)
            frames.append(fname)
        else:
            time.sleep(args.delay)

        print(f"[{step+1:03d}/{args.steps}] rate={rate:.5f} pred={pred} entropy={entropy:.3f} hit={hit}")

    if args.save_gif:
        from PIL import Image
        imgs = [Image.open(f) for f in frames]
        imgs[0].save(args.save_gif, save_all=True, append_images=imgs[1:], duration=120, loop=0)
        for f in frames:
            os.remove(f)
        print(f"saved {args.save_gif}")
    else:
        plt.show()


def run_text(args):
    cache_path = os.path.join(os.path.dirname(__file__), ".tinyshakespeare_cache.txt")
    model, stoi, itos = train_charlstm(cache_path, epochs=args.train_epochs, seed=args.seed)
    baseline_state = copy.deepcopy(model.state_dict())
    prompt = args.prompt

    if not args.reset_each_step:
        model.load_state_dict(baseline_state)

    for step in range(args.steps):
        if args.reset_each_step:
            model.load_state_dict(baseline_state)
            rate = (step + 1) / args.steps * args.max_rate
        else:
            rate = args.rate

        hit = corrupt_step(model, args.corrupt, rate, args.layer)
        has_nan = any(torch.isnan(p).any() or torch.isinf(p).any() for p in model.parameters())

        if has_nan:
            text_out = "[weights collapsed to NaN/Inf — model output undefined]"
        else:
            text_out = generate(model, stoi, itos, prompt, n_chars=args.gen_chars, temperature=args.temperature)

        print(f"\n--- step {step+1}/{args.steps} | {args.corrupt} rate={rate:.5f} | params hit={hit} ---")
        print(text_out)
        time.sleep(args.delay)


def build_parser():
    p = argparse.ArgumentParser(description="inject live corruption into model weights and watch inference degrade")
    p.add_argument("--mode", choices=["image", "text"], required=True)
    p.add_argument("--corrupt", choices=["bitflip", "bitflip-catastrophic", "noise", "prune-random", "prune-magnitude"], default="noise")
    p.add_argument("--layer", default="all")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rate", type=float, default=0.01)
    p.add_argument("--max-rate", type=float, default=0.5)
    p.add_argument("--reset-each-step", action="store_true")
    p.add_argument("--delay", type=float, default=0.15)
    p.add_argument("--train-epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class-idx", type=int, default=0)
    p.add_argument("--save-gif", default=None)
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--gen-chars", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.8)
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "image":
        run_image(args)
    else:
        run_text(args)


if __name__ == "__main__":
    main()
