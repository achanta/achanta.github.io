#!/usr/bin/env python3
"""Figures for "Associative Memory in Machines".

Usage:  python figures.py
Writes the SVG figures next to this file and prints the numbers quoted in the
text. Needs only numpy and matplotlib; every experiment uses a fixed seed.

Conventions follow the article: keys and values are random unit vectors, a
query is an exact stored key, and the interference-to-signal ratio (ISR) is
the RMS over random values, sqrt(sum_{i != j} w_i^2) / w_j, where w_i is the
weight a read rule gives to memory i.
"""
from math import erfc, sqrt
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
RED, GREY, BLUE, GREEN, PURPLE, ORANGE, BROWN = (
    "#d62728", "#8c8c8c", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b")
KEY_C, VAL_C, QRY_C, MEM_C = "#dbeafe", "#fee2e2", "#d1fae5", "#ede9fe"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "svg.hashsalt": "associative-memory",
})

D_K = 64
BETA = 8.0


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {name}")


def unit_rows(rng, n, d):
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sphere_sims(rng, d, size):
    """Cosine between a fixed unit vector and `size` random unit vectors in R^d."""
    a = (d - 1) / 2
    return 2 * rng.beta(a, a, size) - 1


def sphere_mean(fn, d, n=400_001):
    """E[fn(s)] for the cosine s between two random unit vectors in R^d."""
    s = np.linspace(-1, 1, n)[1:-1]
    logw = (d - 3) / 2 * np.log1p(-s**2)
    w = np.exp(logw - logw.max())
    return np.sum(w * fn(s)) / np.sum(w)


READ_RULES = {
    # name: (weight relative to the target's, label, colour)
    "linear": (lambda s: s, "linear $s$ (outer product)", GREY),
    "relu": (lambda s: np.maximum(s, 0), "ReLU$(s)$ (MLP)", ORANGE),
    "relu2": (lambda s: np.maximum(s, 0) ** 2, "ReLU$(s)^2$ (GLU MLP)", GREEN),
    "relu3": (lambda s: np.maximum(s, 0) ** 3, "ReLU$(s)^3$", BROWN),
    "softmax": (lambda s: np.exp(BETA * (s - 1)), r"$e^{\beta s}$, $\beta=8$ (attention)", BLUE),
}


def capacity(rule, d=D_K):
    """M at which the RMS interference equals the signal: 1 + 1 / E[g(s)^2]."""
    g = READ_RULES[rule][0]
    return 1 + 1 / sphere_mean(lambda s: g(s) ** 2, d)


def isr_curve(rule, Ms, d=D_K):
    g = READ_RULES[rule][0]
    m2 = sphere_mean(lambda s: g(s) ** 2, d)
    return np.sqrt((np.asarray(Ms) - 1) * m2)


def crossing(Ms, isr):
    """Interpolated M where an increasing ISR curve crosses 1 (log-log)."""
    Ms, isr = np.asarray(Ms, float), np.asarray(isr, float)
    i = np.argmax(isr >= 1)
    if isr[i] < 1:
        return np.nan
    if i == 0:
        return Ms[0]
    x0, x1, y0, y1 = np.log(Ms[i - 1]), np.log(Ms[i]), np.log(isr[i - 1]), np.log(isr[i])
    return float(np.exp(x0 + (0 - y0) * (x1 - x0) / (y1 - y0)))


# --------------------------------------------------------------------------
# Figure 1: write with outer products, read with a matrix-vector product
# --------------------------------------------------------------------------
def draw_matrix(ax, x, y, M, color, cell=0.7, fmt="{:g}", label=None, label_dy=0.12):
    M = np.round(np.atleast_2d(M), 2) + 0.0
    rows, cols = M.shape
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x + c * cell, y - (r + 1) * cell), cell, cell,
                                   facecolor=color, edgecolor="#555", lw=0.8))
            ax.text(x + (c + 0.5) * cell, y - (r + 0.5) * cell, fmt.format(M[r, c]),
                    ha="center", va="center", fontsize=9)
    if label:
        ax.text(x + cols * cell / 2, y + label_dy, label, ha="center", va="bottom", fontsize=9.5)
    return x + cols * cell, y - rows * cell / 2


def op(ax, x, y, s, size=15):
    ax.text(x, y, s, ha="center", va="center", fontsize=size, color="#444")


def fig_write_read():
    k1, k2 = np.array([1.0, 0.0]), np.array([0.6, 0.8])
    v1, v2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    W = np.outer(v1, k1) + np.outer(v2, k2)
    K, V = np.stack([k1, k2]), np.stack([v1, v2])
    Wstar = V.T @ np.linalg.inv(K @ K.T) @ K
    assert np.allclose(W @ k1, [1, 0.6]) and np.allclose(Wstar @ k1, [1, 0])

    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(-0.1, 9.8)
    ax.axis("off")
    ax.set_aspect("equal")

    def row_title(y, s):
        ax.text(0.0, y, s, ha="left", va="center", fontsize=10.5, fontweight="bold")

    def note(x, y, s):
        ax.text(x, y, s, ha="left", va="center", fontsize=9, color="#444")

    # Row 1: write
    row_title(9.45, "Write: add one outer product per memory")
    y = 8.5
    xe, ym = draw_matrix(ax, 0.4, y, np.outer(v1, k1), MEM_C, label=r"$v_1 k_1^\top$")
    ax.text(1.1, y - 1.55, "$v_1=(1,0)$\n$k_1=(1,0)$", ha="center", va="top", fontsize=8.5)
    op(ax, xe + 0.6, ym, "+")
    x2 = xe + 1.2
    xe, _ = draw_matrix(ax, x2, y, np.outer(v2, k2), MEM_C, label=r"$v_2 k_2^\top$")
    ax.text(x2 + 0.7, y - 1.55, "$v_2=(0,1)$\n$k_2=(0.6,0.8)$", ha="center", va="top", fontsize=8.5)
    op(ax, xe + 0.6, ym, "=")
    xe, _ = draw_matrix(ax, xe + 1.2, y, W, MEM_C, label="$W$")
    note(xe + 0.5, ym, "the two memories now share\nthe same four numbers")

    # Row 2: read
    row_title(5.95, r"Read: multiply by a query (here the stored key $k_1$)")
    y = 5.0
    xe, ym = draw_matrix(ax, 0.4, y, W, MEM_C, label="$W$")
    op(ax, xe + 0.5, ym, r"$\times$", 13)
    xe, _ = draw_matrix(ax, xe + 1.0, y, k1[:, None], QRY_C, label="$k_1$")
    op(ax, xe + 0.5, ym, "=")
    xe, _ = draw_matrix(ax, xe + 1.0, y, (W @ k1)[:, None], "#dde3ea", label="recall")
    op(ax, xe + 0.5, ym, "=")
    xs = xe + 1.0
    xe, _ = draw_matrix(ax, xs, y, v1[:, None], VAL_C, label="$v_1$")
    ax.text(xs + 0.35, y - 1.55, "signal", ha="center", va="top", fontsize=9, color=RED)
    op(ax, xe + 0.45, ym, "+")
    ax.text(xe + 1.3, ym, r"$0.6\times$", ha="center", va="center", fontsize=10.5)
    xi = xe + 1.95
    xe, _ = draw_matrix(ax, xi, y, v2[:, None], "#eeeeee", label="$v_2$")
    ax.text(xi + 0.35, y - 1.55, "interference", ha="center", va="top", fontsize=9, color="#555")
    note(xe + 0.5, ym, r"$0.6 = k_2^\top k_1$: the second key" "\nresembles the query")

    # Row 3: optimal write
    row_title(2.45, r"Fit instead of add: $W^\star = V^\top (K K^\top)^{-1} K$ recalls both exactly")
    y = 1.5
    xe, ym = draw_matrix(ax, 0.4, y, Wstar, MEM_C, cell=0.85, label=r"$W^\star$")
    op(ax, xe + 0.5, ym, r"$\times$", 13)
    xe, _ = draw_matrix(ax, xe + 1.0, y, k1[:, None], QRY_C, label="$k_1$")
    op(ax, xe + 0.5, ym, "=")
    xe, _ = draw_matrix(ax, xe + 1.0, y, (Wstar @ k1)[:, None], VAL_C, label="$v_1$")
    note(xe + 0.5, ym, "the negative entry cancels the part of $k_1$\n"
         "that the two keys share: no interference")
    save(fig, "fig-write-read.svg")


# --------------------------------------------------------------------------
# Figure 2: interference adds up like a random walk
# --------------------------------------------------------------------------
def typical_walk_seed(Ms, tol=(0.8, 1.25)):
    """First seed whose linear-read walks all land near the RMS prediction."""
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        sims = sphere_sims(rng, D_K, Ms[-1])
        ang = rng.uniform(0, 2 * np.pi, Ms[-1])
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
        ok = True
        for M in Ms:
            end = np.sum(sims[: M - 1, None] * dirs[: M - 1], 0)
            ratio = np.linalg.norm(end) / np.sqrt((M - 1) / D_K)
            ok &= tol[0] <= ratio <= tol[1]
        if ok:
            return seed, sims, dirs
    raise RuntimeError("no typical seed found")


def fig_interference_walk():
    Ms = [16, 256, 4096]
    seed, sims, dirs = typical_walk_seed(Ms)
    print(f"  walk seed {seed}")
    rules = [("linear", "outer product (linear read)"), ("softmax", r"attention, $\beta = 8$")]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.9))
    for c, M in enumerate(Ms):
        for r, (name, title) in enumerate(rules):
            w = READ_RULES[name][0](sims[: M - 1])
            p = np.vstack([[0, 0], [1, 0], [1, 0] + np.cumsum(w[:, None] * dirs[: M - 1], 0)])
            half = 1.1 * max(0.65, np.abs(p - p.mean(0)).max())
            ctr = p.mean(0)
            ax = axes[r, c]
            ax.plot(p[1:, 0], p[1:, 1], color=GREY, lw=0.6, alpha=0.8)
            ax.annotate("", xy=(1, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2, mutation_scale=12))
            ax.annotate("", xy=p[-1], xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, mutation_scale=10))
            isr = np.linalg.norm(p[-1] - [1, 0])
            ax.set_xlim(ctr[0] - half, ctr[0] + half)
            ax.set_ylim(ctr[1] - half, ctr[1] + half)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color("#ccc")
            ax.text(0.03, 0.97, f"interference / signal = {isr:.2f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8.5)
            if r == 0:
                ax.set_title(f"$M = {M}$ memories", fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=9.5)
    fig.legend(handles=[plt.Line2D([], [], color=RED, lw=2.2, label="target value (signal)"),
                        plt.Line2D([], [], color=GREY, lw=1, label="weighted other values, head to tail"),
                        plt.Line2D([], [], color=BLUE, lw=1.6, label="what is recalled")],
               loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig-interference-walk.svg")


# --------------------------------------------------------------------------
# Figure 3: capacity of the outer-product and the optimal linear store
# --------------------------------------------------------------------------
def fig_capacity_linear():
    rng = np.random.default_rng(2)
    Ms = np.unique(np.round(np.geomspace(16, 16384, 31)).astype(int))
    hebb = []
    for M in Ms:
        hebb.append(np.sqrt(np.mean([np.sum(sphere_sims(rng, D_K, M - 1) ** 2) for _ in range(8)])))
    Ms_opt = np.array([65, 66, 68, 72, 80, 96, 112, 128, 160, 256, 512, 1024, 2048, 4096, 8192, 16384])
    opt = []
    for M in Ms_opt:
        vals = []
        for _ in range(4):
            K = unit_rows(rng, M, D_K)
            G = np.linalg.inv(K.T @ K)
            P = np.einsum("ij,jk,ik->i", K, G, K)
            vals.append(np.mean((1 - P) / P))
        opt.append(np.sqrt(np.mean(vals)))
    opt = np.array(opt)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.geomspace(16, 16384, 300)
    ax.plot(x, np.sqrt((x - 1) / D_K), color=GREY, lw=1.5, label=r"outer product, theory $\sqrt{M/d_k}$")
    ax.plot(Ms, hebb, "o", color=GREY, ms=3.5, label="outer product, simulated")
    xo = np.geomspace(D_K * 1.0001, 16384, 300)
    ax.plot(xo, np.sqrt(xo / D_K - 1), color=PURPLE, lw=1.5,
            label=r"optimal linear, theory $\sqrt{M/d_k - 1}$")
    ax.plot(Ms_opt, opt, "s", color=PURPLE, ms=3.5, label="optimal linear, simulated")
    ax.axhline(1, color=RED, ls="--", lw=1)
    ax.text(15000, 0.85, "interference = signal", color=RED, fontsize=8.5, ha="right", va="top")
    ax.axvspan(16, D_K, color=PURPLE, alpha=0.06)
    ax.text(22, 0.06, "optimal store:\nexact recall\nfor $M \\leq d_k$", color=PURPLE, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(16, 16384)
    ax.set_ylim(0.05, 25)
    ax.set_xlabel(f"number of stored memories $M$  (key dimension $d_k = {D_K}$)")
    ax.set_ylabel("interference / signal")
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "fig-capacity-linear.svg")
    print(f"  outer product: capacity ~ {crossing(Ms, hebb):.0f}; optimal: ~ {crossing(Ms_opt, opt):.0f}")


# --------------------------------------------------------------------------
# Figure 4: read rules suppress weak matches; capacity of each rule
# --------------------------------------------------------------------------
def fig_read_rules():
    rng = np.random.default_rng(3)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw=dict(width_ratios=[1, 1.25]))

    s = np.linspace(-1, 1, 801)
    for name in READ_RULES:
        g, label, col = READ_RULES[name]
        a.plot(s, g(s), color=col, lw=1.6, label=label)
    sd = 1 / np.sqrt(D_K)
    dens = np.exp(-0.5 * (s / sd) ** 2)
    a.fill_between(s, 0, 0.55 * dens, color=GREY, alpha=0.18, lw=0)
    a.annotate("where random\nother keys sit\n($d_k = 64$)", xy=(-0.12, 0.3), xytext=(-0.62, 0.3),
               ha="center", va="center", fontsize=8.5, color="#555",
               arrowprops=dict(arrowstyle="->", color="#888"))
    a.plot([1], [1], "o", color=RED, ms=6, zorder=5)
    a.text(0.97, 1.03, "target", color=RED, ha="right", va="bottom", fontsize=8.5)
    a.set_xlim(-1, 1.02)
    a.set_ylim(-0.45, 1.12)
    a.set_xlabel(r"similarity $s = k_i^\top x$")
    a.set_ylabel("weight relative to the target")
    a.set_title("(a) read rules", fontsize=10)
    a.legend(fontsize=8.2, loc="upper left")

    Ms = np.unique(np.round(np.geomspace(2, 4.2e6, 60)).astype(int))
    short = sphere_sims(rng, D_K, (32, 16384))
    long = sphere_sims(rng, D_K, int(Ms[-1]))
    for name in READ_RULES:
        g, label, col = READ_RULES[name]
        cs_short = np.cumsum(g(short) ** 2, axis=1).mean(0)
        sel = Ms[Ms <= 16384]
        isr = list(np.sqrt(cs_short[sel - 2]))
        if name == "softmax":
            cs_long = np.cumsum(g(long) ** 2)
            big = Ms[Ms > 16384]
            sel = np.concatenate([sel, big])
            isr += list(np.sqrt(cs_long[big - 2]))
        xs = np.geomspace(2, Ms[-1], 300)
        b.plot(xs, isr_curve(name, xs), color=col, lw=1.4)
        b.plot(sel, isr, "o", color=col, ms=2.6)
        b.plot([capacity(name)], [1], "v", color=col, ms=7, zorder=5)
    b.axhline(1, color=RED, ls="--", lw=1)
    b.text(2.3, 1.25, "recall fails above", color=RED, fontsize=8.5,
           bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(2, 4.2e6)
    b.set_ylim(1e-3, 40)
    b.set_xlabel(r"number of stored memories $M$ ($d_k = 64$)")
    b.set_ylabel("interference / signal")
    b.set_title("(b) capacity: where each curve crosses 1 (triangles)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig-read-rules.svg")
    for name in READ_RULES:
        print(f"  capacity {name:8s} d_k=64: {capacity(name):,.0f}")
    print(f"  softmax Gaussian approx e^(2b(1-b/d)) = {np.exp(2 * BETA * (1 - BETA / D_K)):,.0f}")


# --------------------------------------------------------------------------
# Figure 5: LSTM (vector of registers) versus mLSTM (matrix memory)
# --------------------------------------------------------------------------
def heat(fig, rect, A, title=None, vmax=1.0, cmap="RdBu_r", label=None, vmin=None):
    ax = fig.add_axes(rect)
    ax.imshow(A, cmap=cmap, vmin=-vmax if vmin is None else vmin, vmax=vmax, aspect="equal",
              interpolation="nearest")
    ax.set_xticks(np.arange(A.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(A.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5, pad=4)
    if label:
        ax.set_xlabel(label, fontsize=8.5, labelpad=3)
    return ax


def fig_lstm_vs_matrix():
    rng = np.random.default_rng(5)
    d = 6
    c_prev = rng.uniform(-0.9, 0.9, (d, 1))
    f = np.array([[0.95, 0.9, 0.1, 0.97, 0.05, 0.92]]).T
    i = 1 - f + rng.uniform(-0.05, 0.05, (d, 1))
    z = rng.uniform(-1, 1, (d, 1))
    c_new = f * c_prev + i * z
    C_prev = 0.35 * rng.standard_normal((d, d))
    k = rng.standard_normal(d)
    k /= np.linalg.norm(k)
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    vk = 1.6 * np.outer(v, k)
    C_new = 0.8 * C_prev + vk

    fig = plt.figure(figsize=(9.2, 4.2))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.axis("off")
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)

    bg.text(0.02, 0.95, "(a) LSTM: a bank of $d$ registers at fixed addresses", fontsize=10.5,
            fontweight="bold", va="top")
    y0, h = 0.36, 0.44
    wv = 0.035
    xs = [0.04, 0.13, 0.22, 0.31, 0.40]
    heat(fig, [xs[0], y0, wv, h], c_prev, label="$c_{t-1}$")
    bg.text(xs[0] + wv + 0.027, y0 + h / 2, r"$\odot$", fontsize=13, ha="center", va="center")
    heat(fig, [xs[1], y0, wv, h], f, cmap="Greens", vmin=0, vmax=1.1, label="$f_t$ keep")
    bg.text(xs[1] + wv + 0.027, y0 + h / 2, "+", fontsize=13, ha="center", va="center")
    heat(fig, [xs[2], y0, wv, h], i, cmap="Oranges", vmin=0, vmax=1.1, label="$i_t$ write")
    bg.text(xs[2] + wv + 0.027, y0 + h / 2, r"$\odot$", fontsize=13, ha="center", va="center")
    heat(fig, [xs[3], y0, wv, h], z, label="$z_t$ new")
    bg.text(xs[3] + wv + 0.027, y0 + h / 2, "=", fontsize=13, ha="center", va="center")
    heat(fig, [xs[4], y0, wv, h], c_new, label="$c_t$")
    bg.text(0.235, 0.21,
            "slot $j$ only ever talks to slot $j$: addresses are positions,\n"
            "so slots never interfere, but the whole memory is $d$ numbers.\n"
            r"Read: $h_t = o_t \odot \tanh(c_t)$.  GRU: the same with $f_t = 1 - i_t$.",
            ha="center", va="top", fontsize=8.8)

    bg.plot([0.49, 0.49], [0.05, 0.92], color="#ddd", lw=1)
    bg.text(0.52, 0.95, "(b) mLSTM: a matrix addressed by content", fontsize=10.5,
            fontweight="bold", va="top")
    hw = 0.115
    hh = hw * 9.2 / 4.2
    yb = y0 + (h - hh) / 2
    xa, xb, xc = 0.51, 0.705, 0.86
    heat(fig, [xa, yb, hw, hh], C_prev, vmax=0.9, label="$C_{t-1}$")
    bg.text((xa + hw + xb) / 2, yb + hh / 2, r"$\times f_t \; + \; i_t \times$", fontsize=9.5,
            ha="center", va="center")
    heat(fig, [xb, yb, hw, hh], vk, vmax=0.9, label=r"$v_t k_t^\top$ (rank one)")
    bg.text((xb + hw + xc) / 2, yb + hh / 2, "=", fontsize=13, ha="center", va="center")
    heat(fig, [xc, yb, hw, hh], C_new, vmax=0.9, label="$C_t$")
    bg.text(0.755, 0.21,
            "every write touches every entry; a query compares itself\n"
            "with all stored keys at once, so about $d$ vector memories fit.\n"
            r"Read: $h_t = o_t \odot C_t q_t \,/\, \max(|n_t^\top q_t|, 1)$.",
            ha="center", va="top", fontsize=8.8)
    save(fig, "fig-lstm-vs-matrix.svg")


# --------------------------------------------------------------------------
# Figure 6: write rules over time -- recall versus age, and overwriting
# --------------------------------------------------------------------------
def recall_cos(S, K, V):
    R = K @ S.T
    return np.sum(R * V, 1) / np.maximum(np.linalg.norm(R, axis=1), 1e-12)


def write_rules_sim(d=D_K, T=512, trials=24, gamma=0.98, seed=6):
    rng = np.random.default_rng(seed)
    names = ["hebb", "decay", "delta", "gdelta", "ls", "softmax"]
    acc = {n: np.zeros(T) for n in names}
    for _ in range(trials):
        K, V = unit_rows(rng, T, d), unit_rows(rng, T, d)
        acc["hebb"] += recall_cos(V.T @ K, K, V)
        w = gamma ** (T - 1 - np.arange(T))
        acc["decay"] += recall_cos((V * w[:, None]).T @ K, K, V)
        S, G = np.zeros((d, d)), np.zeros((d, d))
        for t in range(T):
            S += np.outer(V[t] - S @ K[t], K[t])
            G = gamma * G
            G += np.outer(V[t] - G @ K[t], K[t])
        acc["delta"] += recall_cos(S, K, V)
        acc["gdelta"] += recall_cos(G, K, V)
        acc["ls"] += recall_cos(V.T @ K @ np.linalg.inv(K.T @ K), K, V)
        A = np.exp(BETA * (K @ K.T))
        R = (A / A.sum(1, keepdims=True)) @ V
        acc["softmax"] += np.sum(R * V, 1) / np.linalg.norm(R, axis=1)
    age = T - 1 - np.arange(T)
    return age, {n: acc[n] / trials for n in names}


def overwrite_sim(d=D_K, gap=30, trials=400, gamma=0.98, seed=7):
    rng = np.random.default_rng(seed)
    res = {n: np.zeros(2) for n in ["hebb", "decay", "delta", "softmax"]}
    for _ in range(trials):
        kstar = unit_rows(rng, 1, d)[0]
        vo, vn = unit_rows(rng, 2, d)
        vn -= (vn @ vo) * vo
        vn /= np.linalg.norm(vn)
        Kf, Vf = unit_rows(rng, 2 * gap, d), unit_rows(rng, 2 * gap, d)
        K = np.vstack([kstar, Kf[:gap], kstar, Kf[gap:]])
        V = np.vstack([vo, Vf[:gap], vn, Vf[gap:]])
        T = len(K)
        w = gamma ** (T - 1 - np.arange(T))
        S = {"hebb": V.T @ K, "decay": (V * w[:, None]).T @ K}
        Sd = np.zeros((d, d))
        for t in range(T):
            Sd += np.outer(V[t] - Sd @ K[t], K[t])
        S["delta"] = Sd
        for n, M in S.items():
            r = M @ kstar
            res[n] += [r @ vo, r @ vn]
        a = np.exp(BETA * (K @ kstar))
        r = (a / a.sum()) @ V
        res["softmax"] += [r @ vo, r @ vn]
    return {n: v / trials for n, v in res.items()}


def fig_write_rules():
    age, cos = write_rules_sim()
    ow = overwrite_sim()
    styles = {
        "softmax": (BLUE, "softmax attention"),
        "delta": (GREEN, "delta rule (DeltaNet)"),
        "gdelta": (BROWN, "gated delta rule"),
        "decay": (ORANGE, "forget gate (Mamba-2, mLSTM)"),
        "ls": (PURPLE, "exact least squares (Mesa)"),
        "hebb": (GREY, "outer product (linear attention)"),
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    edges = np.unique(np.round(np.geomspace(1, 512, 34)).astype(int)) - 1
    for n, (col, lab) in styles.items():
        y = cos[n][np.argsort(age)]
        mids = [np.mean(np.arange(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]
        vals = [y[lo:hi].mean() for lo, hi in zip(edges[:-1], edges[1:])]
        a.plot(np.array(mids) + 1, vals, color=col, lw=1.7, label=lab)
    a.axvline(D_K, color="#bbb", ls=":", lw=1)
    a.text(D_K * 1.05, 0.03, "$d_k = 64$ writes ago", fontsize=8, color="#777")
    a.set_xscale("log")
    a.set_xlim(1, 512)
    a.set_ylim(0, 1.04)
    a.set_xlabel("age of the memory: writes since it was stored (+1)")
    a.set_ylabel("cosine(recalled, stored value)")
    a.set_title(r"(a) 512 writes into a $64 \times 64$ state; gates use $\gamma = 0.98$", fontsize=10)
    a.legend(fontsize=8.2, loc="center right", bbox_to_anchor=(1.0, 0.68))

    names = ["hebb", "decay", "delta", "softmax"]
    labels = ["outer\nproduct", "forget\ngate", "delta\nrule", "softmax\nattention"]
    xs = np.arange(len(names))
    old, new = [ow[n][0] for n in names], [ow[n][1] for n in names]
    b.bar(xs - 0.18, old, 0.36, color="#c7c7c7", label="old value")
    b.bar(xs + 0.18, new, 0.36, color=RED, label="new value")
    for x, o, nv in zip(xs, old, new):
        b.text(x - 0.18, max(o, 0) + 0.02, f"{abs(o) if abs(o) < 0.005 else o:.2f}", ha="center",
               va="bottom", fontsize=7.5)
        b.text(x + 0.18, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.5)
    b.set_xticks(xs, labels, fontsize=8.5)
    b.set_ylim(0, 1.2)
    b.set_ylabel("coefficient in the recall")
    b.set_title("(b) the same key written twice", fontsize=10)
    b.legend(fontsize=8, loc="upper right")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig-write-rules.svg")
    for n in styles:
        c = cos[n]
        print(f"  recall {n:8s}: newest {c[age == 0].mean():.2f}  age 16 {c[age == 16].mean():.2f}  "
              f"age 64 {c[age == 64].mean():.2f}  age 256 {c[age == 256].mean():.2f}  mean {c.mean():.2f}")
    for n in names:
        print(f"  overwrite {n:8s}: old {ow[n][0]:.2f}  new {ow[n][1]:.2f}")
    g = 0.98
    a_star = np.log(D_K * (1 - g**2)) / (2 * np.log(1 / g))
    print(f"  forget-gate horizon a* (gamma=0.98, d=64) = {a_star:.1f}")


# --------------------------------------------------------------------------
# Figure 7: BDH-style sparse positive keys
# --------------------------------------------------------------------------
def threshold_for(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * erfc(mid / sqrt(2)) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sparse_features(U, Dm, b):
    F = np.maximum(U @ Dm.T - b, 0)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


SPARSITIES = [(0.5, "#c49c94", "ReLU, no threshold (50% active)"),
              (0.1, "#e377c2", "10% active"),
              (0.02, PURPLE, "2% active")]


def sparse_kernel(rng, n, d, p, thetas, draws=12):
    Dm = rng.standard_normal((n, d))
    b = threshold_for(p)
    out = np.zeros(len(thetas))
    for _ in range(draws):
        u = unit_rows(rng, 1, d)[0]
        w = rng.standard_normal(d)
        w -= (w @ u) * u
        w /= np.linalg.norm(w)
        U2 = np.cos(thetas)[:, None] * u + np.sin(thetas)[:, None] * w
        F = sparse_features(np.vstack([u, U2]), Dm, b)
        out += F[1:] @ F[0]
    return out / draws


def sparse_isr(rng, n, d, p, Mmax, targets=3, batch=2048):
    Dm = rng.standard_normal((n, d))
    b = threshold_for(p)
    cs = np.zeros(Mmax - 1)
    for _ in range(targets):
        f0 = sparse_features(unit_rows(rng, 1, d), Dm, b)[0]
        w2 = []
        for start in range(0, Mmax - 1, batch):
            m = min(batch, Mmax - 1 - start)
            w2.append((sparse_features(unit_rows(rng, m, d), Dm, b) @ f0) ** 2)
        cs += np.cumsum(np.concatenate(w2))
    return np.sqrt(cs / targets)


def fig_bdh_sparse():
    rng = np.random.default_rng(8)
    n = 8192
    thetas = np.linspace(0, np.pi, 61)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    deg = np.degrees(thetas)
    a.plot(deg, np.cos(thetas), color=GREY, lw=1.5, label=r"dense key, linear read: $\cos\theta$")
    a.plot(deg, np.maximum(np.cos(thetas), 0) ** 2, color=GREEN, lw=1.5, ls="--",
           label=r"dense key, ReLU$^2$ read (GLU MLP)")
    kern = {}
    for p, col, lab in SPARSITIES:
        kern[p] = sparse_kernel(rng, n, D_K, p, thetas)
        a.plot(deg, kern[p], color=col, lw=1.8, label=f"sparse positive key, {lab}")
    a.axvspan(90 - 2 * np.degrees(1 / 8), 90 + 2 * np.degrees(1 / 8), color=GREY, alpha=0.12, lw=0)
    a.text(90, 0.9, "random\ncues", ha="center", fontsize=8.5, color="#555")
    a.set_xlim(0, 180)
    a.set_ylim(-1.02, 1.02)
    a.set_xticks([0, 45, 90, 135, 180])
    a.set_xlabel(r"angle $\theta$ between query cue and stored cue (degrees)")
    a.set_ylabel("weight relative to the target")
    a.set_title("(a) the similarity a linear read actually sees", fontsize=10)
    a.legend(fontsize=8, loc="lower left")

    Mmax = 32768
    Ms = np.unique(np.round(np.geomspace(2, Mmax, 40)).astype(int))
    xs = np.geomspace(2, 4e6, 300)
    b.plot(xs, isr_curve("linear", xs), color=GREY, lw=1.4, label="dense $d_k = 64$, linear read")
    b.plot(xs, isr_curve("relu2", xs), color=GREEN, lw=1.4, ls="--", label="dense $d_k = 64$, ReLU$^2$ read")
    b.plot(xs, isr_curve("softmax", xs), color=BLUE, lw=1.4, ls="--", label=r"dense $d_k = 64$, softmax read")
    caps = {}
    for p, col, lab in SPARSITIES:
        isr = sparse_isr(rng, n, D_K, p, Mmax)
        b.plot(Ms, isr[Ms - 2], color=col, lw=1.8, label=f"sparse, $n = 8192$, {lab.split(' (')[0]}")
        caps[p] = crossing(Ms, isr[Ms - 2])
    isr_small = sparse_isr(rng, 1024, D_K, 0.02, Mmax)
    b.plot(Ms, isr_small[Ms - 2], color=PURPLE, lw=1.2, ls=":", label="sparse, $n = 1024$, 2% active")
    b.axhline(1, color=RED, ls="--", lw=1)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(2, 4e6)
    b.set_ylim(1e-3, 40)
    b.set_xlabel("number of stored memories $M$")
    b.set_ylabel("interference / signal")
    b.set_title("(b) capacity of a linear (Hebbian) store", fontsize=10)
    b.legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    save(fig, "fig-bdh-sparse-keys.svg")
    i90 = np.argmin(np.abs(thetas - np.pi / 2))
    for p, _, _ in SPARSITIES:
        print(f"  sparse p={p}: weight at 90 deg = {kern[p][i90]:.3f}, capacity (n=8192) ~ {caps[p]:,.0f}")
    print(f"  sparse p=0.02, n=1024: capacity ~ {crossing(Ms, isr_small[Ms - 2]):,.0f}")
    return kern, thetas


# --------------------------------------------------------------------------
# Figure 8: the footprint of one write (gradient step) on other queries
# --------------------------------------------------------------------------
def fig_footprint(kern, thetas):
    deg = np.degrees(thetas)
    ntk = (np.sin(thetas) + 2 * (np.pi - thetas) * np.cos(thetas)) / (2 * np.pi)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(deg, np.cos(thetas), color=GREY, lw=1.6, label=r"linear layer: $k^\top q = \cos\theta$")
    ax.plot(deg, ntk, color=ORANGE, lw=1.8, label="two-layer ReLU network (neural tangent kernel)")
    ax.plot(deg, np.maximum(np.cos(thetas), 0) ** 2, color=GREEN, lw=1.6, ls="--",
            label=r"slot memory with ReLU$^2$ read")
    ax.plot(deg, kern[0.02], color=PURPLE, lw=1.6, label="sparse positive code, 2% active")
    ax.plot(deg, np.exp(BETA * (np.cos(thetas) - 1)), color=BLUE, lw=1.6,
            label=r"softmax read, $\beta = 8$")
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvspan(90 - 2 * np.degrees(1 / 8), 90 + 2 * np.degrees(1 / 8), color=GREY, alpha=0.12, lw=0)
    ax.text(90, 0.88, "unrelated\ninputs ($d = 64$)", ha="center", fontsize=8.5, color="#555")
    ax.annotate("broad: generalizes,\nbut interferes", xy=(60, 0.5), xytext=(118, 0.48), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#666"))
    ax.annotate("narrow: recalls precisely,\nbut generalizes little", xy=(27, 0.17), xytext=(22, -0.5),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#666"))
    ax.set_xlim(0, 180)
    ax.set_ylim(-1.02, 1.05)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel(r"angle $\theta$ between the written key $k$ and a later query $q$ (degrees)")
    ax.set_ylabel("change of the output at $q$\n(relative to the change at $k$)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "fig-write-footprint.svg")
    i90 = np.argmin(np.abs(thetas - np.pi / 2))
    print(f"  NTK footprint at 90 deg = {ntk[i90]:.3f}")


# --------------------------------------------------------------------------
# Figure 9: test-time training as two nested loops
# --------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc, ec="#666", fs=9.5, **kw):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, **kw)


def arrow(ax, p, q, col="#555", lw=1.2, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=col, lw=lw,
                                 shrinkA=2, shrinkB=2, **kw))


def fig_ttt_loops():
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.75, 4.75)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 3.9), 10.2, 0.75, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fff7e6", ec=ORANGE, lw=1.2))
    ax.text(5.2, 4.27,
            r"Outer loop, during training only: backpropagate the next-token loss through the inner loop" "\n"
            r"to learn the views $\theta_K, \theta_V, \theta_Q$, the initial memory $W_0$ and the rest of the network",
            ha="center", va="center", fontsize=9.3)

    xs = [2.0, 4.4, 6.8, 9.2]
    ys, yx, yz = 1.95, 0.35, 3.2
    box(ax, 0.6, ys, 0.75, 0.55, "$W_0$", MEM_C)
    for t, x in enumerate(xs, start=1):
        prev = 0.6 if t == 1 else xs[t - 2]
        mid = (prev + x) / 2
        box(ax, x, yx, 0.8, 0.5, f"$x_{t}$", "#f3f4f6")
        box(ax, x, ys, 0.75, 0.55, f"$W_{t}$", MEM_C)
        box(ax, x, yz, 1.75, 0.5, f"$z_{t} = f(\\theta_Q x_{t};\\ W_{t})$", QRY_C, fs=9)
        arrow(ax, (prev + 0.4, ys), (x - 0.4, ys), col=PURPLE, lw=1.6)
        ax.text(mid, ys + 0.12, r"$-\eta\nabla\ell$", ha="center", va="bottom", fontsize=8.5, color=PURPLE)
        arrow(ax, (x - 0.3, yx + 0.27), (mid + 0.15, ys - 0.05), col="#999", lw=0.9,
              connectionstyle="arc3,rad=-0.2")
        arrow(ax, (x, ys + 0.29), (x, yz - 0.27), col="#666")
        arrow(ax, (x + 0.35, yx + 0.27), (x + 0.6, yz - 0.27), col="#bbb", lw=0.8,
              connectionstyle="arc3,rad=0.3")
    ax.text(1.05, 0.95, r"write: $\theta_K x_1$, $\theta_V x_1$", ha="center", fontsize=8, color="#777")
    ax.text(3.0, 1.0, r"read: $\theta_Q x_1$", ha="center", fontsize=8, color="#999")
    ax.text(5.2, -0.4,
            r"Inner loop, at every token and also at test time:  $W_t = W_{t-1} - \eta\, \nabla_W \ell(W_{t-1}; x_t)$,"
            r"   $\ell(W; x_t) = \Vert f(\theta_K x_t; W) - \theta_V x_t \Vert^2$",
            ha="center", va="center", fontsize=9.1, color=PURPLE)
    save(fig, "fig-ttt-loops.svg")


if __name__ == "__main__":
    fig_write_read()
    fig_interference_walk()
    fig_capacity_linear()
    fig_read_rules()
    fig_lstm_vs_matrix()
    fig_write_rules()
    kern, thetas = fig_bdh_sparse()
    fig_footprint(kern, thetas)
    fig_ttt_loops()
