"""Diagrams for the report and slides: python -m src.diagrams"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.viz import INK, INK2, SERIES, save, setup

BLUE, ORANGE = SERIES[0], SERIES[1]


def box(ax, x, y, w, h, text, fc="white", ec=INK2, size=9, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, **kw)


def arrow(ax, a, b, color=INK2, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.2, shrinkA=0, shrinkB=0, **kw))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.set(xlim=(0, 13), ylim=(0, 4.3))
    ax.axis("off")
    box(ax, 0.1, 1.75, 1.0, .8, "x\n(f features)", fc="#f2f2f2")
    for y, lab in [(3.1, "r = 1/n"), (1.75, "r = …"), (.4, "r = 1")]:
        box(ax, 1.9, y, 2.3, .8, f"Dense(f·r), ELU\nDense(f), sigmoid", fc="#e4effc", ec=BLUE)
        ax.text(3.05, y + .9, f"branch {lab}", ha="center", fontsize=8, color=INK2)
        arrow(ax, (1.1, 2.15), (1.9, y + .4))
        arrow(ax, (4.2, y + .4), (4.9, 2.15))
    box(ax, 4.9, 1.6, 1.25, 1.1, "Merge\nadd / avg /\nconcat /\nHadamard", fc="#e4effc", ec=BLUE, size=8.5)
    box(ax, 6.5, 1.75, .95, .8, "Layer\nNorm")
    ax.text(7.95, 2.15, "⊙", ha="center", va="center", fontsize=22, color=INK)
    box(ax, 8.5, 1.75, .95, .8, "Layer\nNorm")
    box(ax, 9.85, 1.75, 1.2, .8, "TrA\nz · σ(W$_t$)", fc="#fdeadf", ec=ORANGE)
    box(ax, 11.45, 1.75, 1.45, .8, "2 × Dense(f), ELU\noutput layer", size=8.5)
    for a, b in [(6.15, 6.5), (7.45, 7.77), (8.14, 8.5), (9.45, 9.85), (11.05, 11.45)]:
        arrow(ax, (a, 2.15), (b, 2.15))
    ax.plot([.6, .6, 7.95], [1.75, .12, .12], color=INK2, lw=1.2)
    arrow(ax, (7.95, .12), (7.95, 1.92))
    ax.text(6.35, .2, "skip: x", fontsize=8, color=INK2, ha="center")
    ax.annotate("W$_{lz}$: value used\nto explain the model", (8.3, 2.2), (8.3, 3.35), ha="center", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))
    save(fig, "diagram_ama.png")


def nested_cv():
    """Three numbered steps: outer loop (scoring), inner loop (tuning, blue part only), refit and score once."""
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.set(xlim=(0, 13), ylim=(0, 4.3))
    ax.axis("off")
    LIGHT, YELLOW = "#cfe2fa", SERIES[3]

    def cell(x, y, w, fc, text="", size=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, .4, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec="none"))
        if text:
            ax.text(x + w / 2, y + .2, text, ha="center", va="center", fontsize=size, color=INK)

    def title(x, n, head):
        ax.text(x, 4.05, f"{n}  {head}", fontsize=14, fontweight="bold", color=INK, va="center")

    # 1: outer loop, 5 rounds; the blue part of round 1 is outlined
    title(0, "1", "Outer loop: scoring")
    x0, w, g = .95, .78, .06
    for i in range(5):
        y = 3.2 - i * .5
        ax.text(0, y + .2, f"round {i + 1}", va="center", fontsize=10.5, color=INK, fontweight="bold" if i == 0 else None)
        for j in range(5):
            cell(x0 + j * (w + g), y, w, ORANGE if i == j else LIGHT, "test" if i == j else "")
    ax.add_patch(FancyBboxPatch((x0 + (w + g) - .05, 3.15), 4 * (w + g) - g + .1, .5,
                                boxstyle="round,pad=0,rounding_size=0.06", fc="none", ec=INK, lw=1.8))

    # 2: inner loop on the blue part of round 1
    title(5.95, "2", "Inner loop: tuning")
    arrow(ax, (5.2, 3.4), (5.9, 3.4))
    for i in range(3):
        for j in range(3):
            cell(5.95 + j * 1.01, 3.2 - i * .5, .95, YELLOW if i == j else LIGHT, "validation" if i == j else "", 9.5)
    ax.text(5.95, 1.55, "Optuna: 20 settings,\nkeep the best", fontsize=11, color=INK, va="center")

    # 3: refit and score once
    title(9.5, "3", "Score round 1")
    arrow(ax, (9.05, 2.65), (9.45, 3.1))
    box(ax, 9.5, 2.9, 3.4, .75, "Train the best setting\non the blue part", size=11.5)
    arrow(ax, (11.2, 2.9), (11.2, 2.45))
    box(ax, 9.5, 1.7, 3.4, .75, "Score once on\nthe orange part", fc="#fdeadf", ec=ORANGE, size=11.5)
    ax.text(9.5, 1.2, "Repeat for rounds 2 to 5", fontsize=11, color=INK, va="center")

    box(ax, .95, .1, 11.95, .5, "Preprocessing is fitted on the blue part only", fc="#f2f2f2", size=11.5)
    save(fig, "diagram_nested_cv.png")


if __name__ == "__main__":
    setup()
    architecture()
    nested_cv()
