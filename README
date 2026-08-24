# weight-glitcher

Injects live corruption into a model's weights mid-inference and shows the output degrade/hallucinate in real time.

Two built-in targets, both trained from scratch in seconds on CPU (no external model downloads):
- **image**: TinyCNN classifying synthetic shapes (circle/square/triangle/cross)
- **text**: char-level LSTM trained on tiny-shakespeare

Corruption modes:
- `bitflip` — random bit flips in float32 mantissa
- `bitflip-catastrophic` — flips exponent/sign bits (near-instant NaN collapse)
- `noise` — additive Gaussian noise scaled to each tensor's std
- `prune-random` — random weight zeroing
- `prune-magnitude` — zeroes smallest-magnitude weights first

## Install
```
python -m pip install -r requirements.txt
```

## Usage

Image mode, live matplotlib window, corruption compounds every step:
```
python glitcher.py --mode image --corrupt noise --rate 0.02 --steps 40
```

Image mode, non-compounding sweep from clean baseline to `--max-rate`, saved as gif:
```
python glitcher.py --mode image --corrupt prune-magnitude --reset-each-step --max-rate 0.9 --steps 20 --save-gif decay.gif
```

Text mode, streamed to terminal:
```
python glitcher.py --mode text --corrupt bitflip --rate 0.001 --steps 15 --prompt "ROMEO:\n"
```

Target a specific layer instead of all params (substring match on parameter name, e.g. `conv1`, `fc2`, `lstm`):
```
python glitcher.py --mode image --corrupt prune-magnitude --layer conv2 --rate 0.05 --steps 30
```

## Flags
`--reset-each-step` restores clean weights before each step and applies a fresh rate scaled up to `--max-rate` (clean sweep). Without it, corruption compounds on the live weights every step at a fixed `--rate` (true "glitching a running model").

## credits
lololololololol signed by kds1123001 aka ezdomernuggetkid
