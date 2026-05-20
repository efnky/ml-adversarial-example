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

The project runs on macOS, Linux, and Windows with the same Python source.
Only the venv activation command differs.

### 1. Create and activate a virtual environment

**macOS / Linux (bash, zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.

**Windows (cmd.exe):**

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` pulls CPU builds of `torch` / `torchvision` from PyPI,
which work on Windows, Linux, and macOS. If you want a specific CUDA build
of PyTorch instead, install it from the official PyTorch index *first* and
then run the line above:

```bash
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r requirements.txt
```

### 3. (Optional) Pre-train a naive baseline

```bash
python train.py --mode naive --epochs 3 --out models/naive.pt
```

The first run downloads MNIST into `./data/` (override with the
`MNIST_ROOT` environment variable). If you skip this step the Streamlit
app will offer to train a quick 1-epoch baseline from the **FGSM Attack
Demo** tab.

### 4. Launch the app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically <http://localhost:8501>).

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

## Platform notes

* All file paths use `pathlib.Path`, so forward/backslash differences are
  handled transparently. Checkpoints land in `./models/`, the MNIST cache
  in `./data/`.
* `DataLoader` is created with `num_workers=0` by default. This keeps the
  app working on Windows without needing the
  `if __name__ == "__main__":` multiprocessing guard. If you bump
  `num_workers` and run on Windows, only do it from the CLI entry point
  in `train.py` (which already has the guard), not from the Streamlit app.
* On macOS, `data.py` reroutes Python's default SSL context through the
  `certifi` CA bundle, because fresh python.org installs ship without
  root certificates and the MNIST download otherwise fails with
  `CERTIFICATE_VERIFY_FAILED`. On Linux and Windows this is a no-op and
  the system trust store is used as usual.
