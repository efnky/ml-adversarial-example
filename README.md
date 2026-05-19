# Explaining and Harnessing Adversarial Examples — Interactive Demo

An interactive educational tool that reproduces the two key ideas from
**Goodfellow et al. (2015), *Explaining and Harnessing Adversarial Examples***:

1. **FGSM attack** — show how a tiny, sign-of-the-gradient perturbation
   completely fools an MLP trained on MNIST.
2. **Adversarial training** — train an MLP on a mix of clean and FGSM-generated
   adversarial images and observe the dramatic gain in robustness over a
   naively trained model.

The app is built with [Streamlit](https://streamlit.io/) and PyTorch.

---

## Quickstart

```bash
# 1. Create a virtual env (recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional but recommended) Pre-train a baseline naive model so the
#    FGSM Demo tab works without waiting. The first run downloads MNIST.
python train.py --mode naive --epochs 3 --out models/naive.pt

# 4. Launch the app
streamlit run app.py
```

If you skip step 3, the app will offer to train a quick naive model on the
**FGSM Attack Demo** tab the first time you open it.

---

## What's inside

| File | Role |
| --- | --- |
| `model.py` | Simple MLP (784 → 256 → 256 → 10) used everywhere |
| `fgsm.py`  | Fast Gradient Sign Method attack |
| `train.py` | Training loops: naive and adversarial; CLI + library API |
| `app.py`   | Streamlit UI with the two interactive tabs |

### Tab 1 — FGSM Attack Demo

* Pick any MNIST test image by index.
* See the clean prediction with its confidence.
* Drag the **ε** slider; the perturbation `ε · sign(∇ₓ L(θ, x, y))` is recomputed
  live and added to the image.
* The three panels (clean / perturbation / adversarial) and the new prediction
  update in real time.

### Tab 2 — Adversarial Training

* Train two models from scratch:
  * a **naive** MLP on clean data,
  * an **adversarial** MLP on 50% clean / 50% FGSM batches.
* Evaluate both on a clean test set and on an FGSM-attacked test set across
  several values of ε and compare them on a single robustness chart.

---

## Notes on the implementation

* All images live in `[0, 1]`. The FGSM step is clamped back to this range so
  adversarial images remain valid pixel intensities, matching the paper.
* During adversarial training we generate the perturbation with the model's
  *current* weights (true on-the-fly FGSM), then concatenate the clean and
  adversarial halves of the batch before a single optimizer step. This matches
  the "training with an adversarial objective" recipe in §5 of the paper.
* The MLP is intentionally small so everything runs on CPU in seconds.
