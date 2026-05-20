# Explaining and Harnessing Adversarial Examples

A small PyTorch project that reproduces the two key ideas from
**Goodfellow, Shlens & Szegedy (2015), *Explaining and Harnessing Adversarial Examples***
on MNIST:

1. **FGSM attack** — a single sign-of-the-gradient step
   $x_{\mathrm{adv}} = x + \varepsilon\,\mathrm{sign}(\nabla_x L(\theta, x, y))$
   is enough to flip the prediction of a vanilla MLP with high confidence.
2. **Adversarial training** — mixing FGSM examples into the training batches
   substantially improves the robustness of the same model.

Everything runs on CPU in a few minutes.

---

## Layout

| File | Role |
| --- | --- |
| `model.py` | Small MLP (784 → 256 → 256 → 10) |
| `fgsm.py`  | Fast Gradient Sign Method attack |
| `data.py`  | MNIST `DataLoader`s |
| `train.py` | Naive / adversarial training loops + CLI |
| `demo.py`  | End-to-end script that produces the result figures |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo.py
```

The first run downloads MNIST into `./data/`, trains a naive and an
adversarial MLP (cached afterwards in `./models/`), and writes two figures
into `./figures/`:

* `figures/fgsm_examples.png` — clean image / `sign(∇ₓL)` / adversarial image
  for several test samples, with the naive model's predictions.
* `figures/robustness_curve.png` — test accuracy of both models as the FGSM
  budget $\varepsilon$ grows.

Useful flags:

```bash
python demo.py --epochs 3 --epsilon 0.25 --n-examples 6
python demo.py --no-show              # save figures, don't open windows
```

Once cached, re-running `demo.py` skips training and just rebuilds the plots.

## Training models directly

`demo.py` is enough for the full pipeline, but the underlying CLI is also
exposed:

```bash
python train.py --mode naive       --epochs 3 --out models/naive.pt
python train.py --mode adversarial --epochs 3 --epsilon 0.25 --out models/adversarial.pt
```

## Notes

* Images live in $[0, 1]$ and FGSM clips back to that range, so adversarial
  images stay valid pixel intensities.
* Adversarial batches are 50% clean / 50% FGSM, with perturbations generated
  on the fly from the model's current weights — matching §5 of the paper.
* On macOS, `data.py` reroutes Python's SSL context through the `certifi` CA
  bundle so the MNIST download works on fresh python.org installs.
