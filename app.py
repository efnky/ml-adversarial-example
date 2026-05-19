"""Streamlit UI for the FGSM / adversarial-training demo.

Tab 1 — FGSM Attack Demo: pick an MNIST image, drag the ε slider, watch the
prediction flip.
Tab 2 — Adversarial Training: train a naive vs adversarial MLP from scratch
and compare their robustness across ε.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import get_test_tensors
from fgsm import fgsm_attack, fgsm_perturbation
from model import MLP, build_model
from train import EpochStats, evaluate, train_model

MODELS_DIR = Path("models")
NAIVE_MODEL_PATH = MODELS_DIR / "naive.pt"

DEVICE = torch.device("cpu")  # everything is small; CPU is fine.

st.set_page_config(
    page_title="Explaining & Harnessing Adversarial Examples",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading MNIST test set…")
def load_test_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    return get_test_tensors()


@st.cache_resource(show_spinner=False)
def load_model_from_disk(path: str) -> MLP | None:
    p = Path(path)
    if not p.exists():
        return None
    model = build_model(DEVICE)
    state = torch.load(p, map_location=DEVICE)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(sd)
    model.eval()
    return model


def quick_train_naive(epochs: int = 1) -> MLP:
    """Train a tiny naive model on the fly when no checkpoint exists."""
    result = train_model(mode="naive", epochs=epochs, device=DEVICE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": result.model.state_dict(), "mode": "naive"}, NAIVE_MODEL_PATH)
    return result.model


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _tensor_to_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().squeeze().numpy()


def show_triptych(
    clean: torch.Tensor,
    perturbation: torch.Tensor,
    adversarial: torch.Tensor,
    epsilon: float,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))

    axes[0].imshow(_tensor_to_np(clean), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Clean  x")

    axes[1].imshow(_tensor_to_np(perturbation), cmap="gray", vmin=-1, vmax=1)
    axes[1].set_title(r"sign$(\nabla_x L)$  (the FGSM direction)")

    axes[2].imshow(_tensor_to_np(adversarial), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(rf"Adversarial  $x + \varepsilon\cdot$sign$(\nabla_x L)$,  $\varepsilon={epsilon:.3f}$")

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def probability_bar(probs: torch.Tensor, true_label: int, header: str) -> None:
    probs_np = probs.detach().cpu().numpy().squeeze()
    pred = int(probs_np.argmax())
    fig, ax = plt.subplots(figsize=(5, 2.4))
    colors = ["#1f77b4"] * 10
    colors[true_label] = "#2ca02c"
    if pred != true_label:
        colors[pred] = "#d62728"
    ax.bar(range(10), probs_np, color=colors)
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1)
    ax.set_ylabel("probability")
    ax.set_title(header)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


# ---------------------------------------------------------------------------
# Tab 1 — FGSM Attack Demo
# ---------------------------------------------------------------------------


def fgsm_demo_tab() -> None:
    st.header("1. FGSM Attack Demo")
    st.markdown(
        r"""
The Fast Gradient Sign Method generates an adversarial example by taking a
single step in the direction that **maximises** the classifier's loss:

$$
x_{\mathrm{adv}} \;=\; x \;+\; \varepsilon\,\mathrm{sign}\!\bigl(\nabla_x\,L(\theta, x, y)\bigr)
$$

Pick any MNIST test image, drag the ε slider, and watch the prediction flip.
        """
    )

    model = load_model_from_disk(str(NAIVE_MODEL_PATH))
    if model is None:
        st.warning(
            "No naive model found at `models/naive.pt`. Train a quick 1-epoch baseline "
            "below or run `python train.py --mode naive --epochs 3 --out models/naive.pt`."
        )
        if st.button("Train a 1-epoch naive baseline now (≈30s on CPU)"):
            with st.spinner("Training naive MLP for 1 epoch…"):
                model = quick_train_naive(epochs=1)
            st.success("Done. Reloading…")
            st.rerun()
        return

    images, labels = load_test_tensors()

    left, right = st.columns([1, 2], gap="large")
    with left:
        idx = st.number_input(
            "MNIST test image index", min_value=0, max_value=images.shape[0] - 1,
            value=7, step=1,
        )
        if st.button("Random image"):
            idx = int(np.random.randint(0, images.shape[0]))
            st.session_state["_random_idx"] = idx
            st.rerun()
        if "_random_idx" in st.session_state:
            idx = st.session_state.pop("_random_idx")

        epsilon = st.slider(
            "ε  (perturbation magnitude)", min_value=0.0, max_value=0.5,
            value=0.15, step=0.005,
        )

        x = images[idx:idx + 1].to(DEVICE)
        y = labels[idx:idx + 1].to(DEVICE)

        with torch.no_grad():
            clean_probs = F.softmax(model(x), dim=1)
        clean_pred = int(clean_probs.argmax(1).item())
        clean_conf = float(clean_probs.max().item())

        perturbation = fgsm_perturbation(model, x, y)
        x_adv = fgsm_attack(model, x, y, epsilon=epsilon)
        with torch.no_grad():
            adv_probs = F.softmax(model(x_adv), dim=1)
        adv_pred = int(adv_probs.argmax(1).item())
        adv_conf = float(adv_probs.max().item())

        st.markdown("### Verdict")
        st.markdown(f"True label: **{int(y.item())}**")
        st.markdown(f"Clean prediction: **{clean_pred}**  (confidence {clean_conf:.2%})")
        if adv_pred == int(y.item()):
            st.success(f"Adversarial prediction: **{adv_pred}**  (confidence {adv_conf:.2%}) — still correct.")
        else:
            st.error(f"Adversarial prediction: **{adv_pred}**  (confidence {adv_conf:.2%}) — fooled.")

    with right:
        show_triptych(x, perturbation, x_adv, epsilon)
        col_a, col_b = st.columns(2)
        with col_a:
            probability_bar(clean_probs, int(y.item()), "Clean softmax")
        with col_b:
            probability_bar(adv_probs, int(y.item()), "Adversarial softmax")

    with st.expander("What am I looking at?"):
        st.markdown(
            r"""
* **Clean image** $x$ on the left: the raw MNIST digit.
* **Middle**: the sign of the loss gradient w.r.t. the input,
  $\mathrm{sign}(\nabla_x L)$. It looks like noise but is in fact the direction
  in pixel space that *increases the classifier's loss the fastest*.
* **Right**: $x_{\mathrm{adv}} = x + \varepsilon\cdot\mathrm{sign}(\nabla_x L)$,
  clipped back to $[0, 1]$. Notice that for small ε the image looks essentially
  unchanged to a human, yet the model's prediction changes — and often with
  *very high* confidence in the wrong class. This is the central observation
  of Goodfellow et al. (2015): deep nets are surprisingly linear in their
  inputs, so a single-step sign-of-gradient perturbation is enough to fool
  them.
            """
        )


# ---------------------------------------------------------------------------
# Tab 2 — Adversarial training comparison
# ---------------------------------------------------------------------------


def _train_with_streamlit_progress(
    mode: str,
    epochs: int,
    epsilon: float,
    eval_epsilon: float,
    progress_bar,
    status_placeholder,
) -> tuple[MLP, list[EpochStats]]:
    history: list[EpochStats] = []

    def cb(stats: EpochStats) -> None:
        history.append(stats)
        progress_bar.progress(stats.epoch / epochs)
        status_placeholder.markdown(
            f"**[{mode}]** epoch {stats.epoch}/{epochs} — "
            f"loss `{stats.train_loss:.4f}`, "
            f"train acc `{stats.train_acc*100:.2f}%`, "
            f"test clean `{stats.test_acc_clean*100:.2f}%`, "
            f"test ε={eval_epsilon:.2f} `{stats.test_acc_adv*100:.2f}%` "
            f"({stats.seconds:.1f}s)"
        )

    result = train_model(
        mode=mode,
        epochs=epochs,
        epsilon=epsilon,
        eval_epsilon=eval_epsilon,
        device=DEVICE,
        progress=cb,
    )
    return result.model, history


def _robustness_curve(
    model: MLP,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilons: list[float],
    batch_size: int = 256,
) -> list[float]:
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size)
    return [evaluate(model, loader, epsilon=eps, device=DEVICE) for eps in epsilons]


def adversarial_training_tab() -> None:
    st.header("2. Adversarial Training")
    st.markdown(
        r"""
Train two MLPs from scratch:

* **Naive** — pure cross-entropy on clean MNIST.
* **Adversarial** — every batch is **50% clean + 50% FGSM(ε)** examples,
  where the perturbations are recomputed *on the fly* with the model's current
  weights.

Then we evaluate both on clean test data **and** on FGSM-attacked test data
across a sweep of ε and plot the robustness curves.
        """
    )

    col_l, col_r = st.columns([1, 1])
    with col_l:
        epochs = st.slider("Epochs (each model)", min_value=1, max_value=8, value=2)
        epsilon = st.slider(
            "ε used during adversarial training",
            min_value=0.05, max_value=0.4, value=0.25, step=0.05,
        )
    with col_r:
        eval_epsilon = st.slider(
            "ε used for the per-epoch robustness probe",
            min_value=0.05, max_value=0.4, value=0.25, step=0.05,
        )
        sweep_max = st.slider(
            "Max ε in the final robustness sweep",
            min_value=0.1, max_value=0.5, value=0.35, step=0.05,
        )

    start = st.button("Train both models", type="primary")

    state_key = "training_results"
    if start:
        st.session_state.pop(state_key, None)

        st.subheader("Training the naive model")
        bar_a = st.progress(0.0)
        status_a = st.empty()
        naive_model, naive_history = _train_with_streamlit_progress(
            mode="naive",
            epochs=epochs,
            epsilon=epsilon,
            eval_epsilon=eval_epsilon,
            progress_bar=bar_a,
            status_placeholder=status_a,
        )

        st.subheader("Training the adversarial model")
        bar_b = st.progress(0.0)
        status_b = st.empty()
        adv_model, adv_history = _train_with_streamlit_progress(
            mode="adversarial",
            epochs=epochs,
            epsilon=epsilon,
            eval_epsilon=eval_epsilon,
            progress_bar=bar_b,
            status_placeholder=status_b,
        )

        st.subheader("Building the robustness sweep")
        with st.spinner("Evaluating both models across ε…"):
            images, labels = load_test_tensors()
            epsilons = list(np.round(np.linspace(0.0, sweep_max, 8), 3))
            naive_curve = _robustness_curve(naive_model, images, labels, epsilons)
            adv_curve = _robustness_curve(adv_model, images, labels, epsilons)

        st.session_state[state_key] = {
            "naive_history": naive_history,
            "adv_history": adv_history,
            "epsilons": epsilons,
            "naive_curve": naive_curve,
            "adv_curve": adv_curve,
            "epsilon": epsilon,
        }

    if state_key not in st.session_state:
        st.info("Set the hyperparameters above and click **Train both models** to begin.")
        return

    data = st.session_state[state_key]
    epsilons = data["epsilons"]
    naive_curve = data["naive_curve"]
    adv_curve = data["adv_curve"]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epsilons, [c * 100 for c in naive_curve], marker="o", label="Naive MLP")
    ax.plot(epsilons, [c * 100 for c in adv_curve], marker="s", label="Adversarially trained MLP")
    ax.axvline(data["epsilon"], color="grey", linestyle="--", alpha=0.6, label=f"Train ε = {data['epsilon']}")
    ax.set_xlabel("Attack ε (FGSM L∞ budget at evaluation time)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Robustness vs attack strength")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig, clear_figure=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Naive model — test accuracy**")
        rows = [{"ε": e, "accuracy": f"{a*100:.2f}%"} for e, a in zip(epsilons, naive_curve)]
        st.table(rows)
    with col2:
        st.markdown("**Adversarial model — test accuracy**")
        rows = [{"ε": e, "accuracy": f"{a*100:.2f}%"} for e, a in zip(epsilons, adv_curve)]
        st.table(rows)

    with st.expander("Per-epoch training trace"):
        for label, history in (("Naive", data["naive_history"]), ("Adversarial", data["adv_history"])):
            st.markdown(f"#### {label}")
            st.table([
                {
                    "epoch": s.epoch,
                    "train loss": f"{s.train_loss:.4f}",
                    "train acc": f"{s.train_acc*100:.2f}%",
                    "test clean": f"{s.test_acc_clean*100:.2f}%",
                    f"test ε": f"{s.test_acc_adv*100:.2f}%",
                    "sec": f"{s.seconds:.1f}",
                }
                for s in history
            ])


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("Explaining & Harnessing Adversarial Examples")
    st.caption(
        "An interactive companion to Goodfellow, Shlens & Szegedy (2015). "
        "MLP on MNIST, everything runs on CPU."
    )

    tab1, tab2 = st.tabs(["FGSM Attack Demo", "Adversarial Training"])
    with tab1:
        fgsm_demo_tab()
    with tab2:
        adversarial_training_tab()


if __name__ == "__main__":
    main()
