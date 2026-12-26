#!/usr/bin/env python3
"""Generate publication-grade 180-DPI comparison figures for Qwen4-35B-A3B vs. Muse Glimmer 1.5 30B on 64 GB Apple M4 Max.

Authors: Chengyi Xu and Nexora — Nexora Research
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"


def make_figures() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    # ======================================================================
    # Figure 1: Hardware Stack — Prefill (ANE Split), Tail Escalation, Memory
    # ======================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2))

    # Panel A: 8K Cold Prefill Latency (Lower = Better) & Decode Comparison
    labels_a = [
        "Qwen4 35B-A3B\nMLX-AD-4bit\n(11.4K prompt)",
        "Glimmer 1.5\nGGUF IQ4_XS\n(ANE Split, 9.5K)",
        "Glimmer 1.5\nGGUF Q4_K_M\n(ANE Split, 9.5K)",
        "Glimmer 1.5\nMLX-4bit\n(GPU-only, 9.5K)",
    ]
    med_a = [32.29, 34.82, 36.12, 80.32]
    worst_a = [34.86, 36.31, 41.92, 81.53]
    colors_a = ["#137333", "#4285f4", "#1a73e8", "#d93025"]
    x_a = np.arange(len(labels_a))
    bars_a = axes[0].bar(x_a, med_a, color=colors_a, width=0.58)
    axes[0].errorbar(
        x_a, med_a,
        yerr=[[0.0] * len(med_a), [max(w - m, 0.0) for m, w in zip(med_a, worst_a)]],
        fmt="none", ecolor="#202124", capsize=4, lw=1.3,
    )
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(labels_a, fontsize=8.4)
    axes[0].set_ylabel("Cold Long-Prompt Wall Time (s, whisker = worst)")
    axes[0].set_title("A. 8K–11K Cold Prefill: ANE Split Beats MLX 2.2x")
    for b, m, wv in zip(bars_a, med_a, worst_a):
        axes[0].text(b.get_x() + b.get_width() / 2, max(m, wv) + 1.8, f"{m:.1f}s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[0].set_ylim(0, 98)

    # Panel B: 8K Effort-Escalation TTFT (Stock Head vs Tail-Anchored Template)
    labels_b = [
        "Qwen4 Stock\n(none->low)\n0% cached",
        "Qwen4 Tail\n(none->low)\n99.75% cached",
        "Glimmer 1.5 Stock\n(low->high)\n1.3% cached",
        "Glimmer 1.5 Tail\n(low->high)\n99.70% cached",
    ]
    med_b = [31.03, 0.37, 30.97, 0.40]
    worst_b = [38.08, 0.71, 35.07, 0.50]
    colors_b = ["#ea4335", "#34a853", "#ea4335", "#1a73e8"]
    x_b = np.arange(len(labels_b))
    bars_b = axes[1].bar(x_b, med_b, color=colors_b, width=0.58)
    axes[1].errorbar(
        x_b, med_b,
        yerr=[[0.0] * len(med_b), [max(w - m, 0.0) for m, w in zip(med_b, worst_b)]],
        fmt="none", ecolor="#202124", capsize=4, lw=1.3,
    )
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(labels_b, fontsize=8.4)
    axes[1].set_ylabel("Mid-Session Escalation TTFT (s, lower = better)")
    axes[1].set_title("B. Tail-Anchored Effort Switching (77x–84x Faster)")
    for b, m, wv in zip(bars_b, med_b, worst_b):
        axes[1].text(b.get_x() + b.get_width() / 2, max(m, wv) + 1.0, f"{m:.2f}s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(0, 46)

    # Panel C: Active Memory Base + 1M-Context KV Cache Scaling on 64 GB M4 Max
    labels_c = [
        "Qwen4 35B-A3B\nMLX-AD-4bit\n(INT8 KV)",
        "Glimmer 1.5\nGGUF Q4_K_M\n(INT8 KV)",
        "Glimmer 1.5\nGGUF Q4_K_M\n(q4_gs32 KV)",
        "Glimmer 1.5\nGGUF IQ4_XS\n(q4_gs32 KV)",
    ]
    base_c = [25.29, 23.26, 23.41, 21.42]
    kv1m_c = [10.06, 6.54, 4.00, 4.00]
    x_c = np.arange(len(labels_c))
    p1 = axes[2].bar(x_c, base_c, color=["#34a853", "#fbbc04", "#1a73e8", "#4285f4"], width=0.56, label="Active Base Footprint (measured)")
    p2 = axes[2].bar(x_c, kv1m_c, bottom=base_c, color="#9aa0a6", alpha=0.82, width=0.56, label="+1M Context KV Cache")
    axes[2].axhline(36.31, color="#d93025", linestyle="--", lw=1.3, label="Observed macOS Starvation (36.3 GiB)")
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels(labels_c, fontsize=8.4)
    axes[2].set_ylabel("Unified Memory Footprint (GiB)")
    axes[2].set_title("C. 64 GB M4 Max Memory + 1M KV Scaling")
    for i, (b, k) in enumerate(zip(base_c, kv1m_c)):
        tot = b + k
        y_pos = max(tot + 0.7, 37.1) if i == 0 else tot + 0.7
        axes[2].text(x_c[i], y_pos, f"{tot:.1f} GiB\n({b:.1f} base)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[2].set_ylim(0, 46)
    axes[2].legend(loc="upper right", fontsize=7.6, frameon=False)

    fig.suptitle("Apple M4 Max (64 GB): Qwen4-35B-A3B (Splash 1.7.7) vs. Muse Glimmer 1.5 30B (Splash 1.9.2 + INT4 DFlash 2)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m4max-qwen4-vs-glimmer15-stack.png", bbox_inches="tight")
    plt.close(fig)

    # ======================================================================
    # Figure 2: Agentic Coding Pass Rate, Token Conciseness & Refusal Audit
    # ======================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2))

    # Panel A: 10-Task Executable Coding Pass Rate (EXTENDED_TASKS)
    policies = ["Direct\n(none, 1536)", "High Unbudgeted\n(1536)", "High Budget 2800\n(4096)", "Direct + Bimodal\nRepair (2800)"]
    q4_pass = [50, 40, 60, 70]
    g15_pass = [60, 50, 80, 80]
    x = np.arange(len(policies))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, q4_pass, width=w, color="#34a853", label="Qwen4-35B-A3B (3B active MoE)")
    b2 = axes[0].bar(x + w / 2, g15_pass, width=w, color="#1a73e8", label="Muse Glimmer 1.5 (30B dense Q4_K_M)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(policies, fontsize=8.5)
    axes[0].set_ylabel("Executable Pass Rate (%, 10 tasks)")
    axes[0].set_title("A. Agentic Coding Pass Rate (EXTENDED_TASKS)")
    for b in b1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{int(b.get_height())}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#137333")
    for b in b2:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{int(b.get_height())}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#174ea6")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="upper left", fontsize=8.0, frameon=False)

    # Panel B: Wall-Clock Suite Time vs. Output Token Conciseness
    modes = ["Direct Suite\n(none, 10 tasks)", "Direct + Bimodal\nRepair Suite"]
    q4_wall = [170.08, 450.38]
    g15_wall = [126.42, 448.73]
    x2 = np.arange(len(modes))
    bw1 = axes[1].bar(x2 - w / 2, q4_wall, width=w, color="#34a853", label="Qwen4-35B-A3B")
    bw2 = axes[1].bar(x2 + w / 2, g15_wall, width=w, color="#1a73e8", label="Muse Glimmer 1.5 Q4_K_M")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(modes, fontsize=9.0)
    axes[1].set_ylabel("Total Wall-Clock Suite Time (s, lower = better)")
    axes[1].set_title("B. Wall Time: Conciseness Offsets Dense Decode")
    ann_q4 = ["170.1s\n(8.4K tok, 50%)", "450.4s\n(70% pass)"]
    ann_g15 = ["126.4s\n(4.2K tok, 60%)", "448.7s\n(11.4K, 80%)"]
    for b, lbl in zip(bw1, ann_q4):
        axes[1].text(b.get_x() + b.get_width() / 2 - 0.03, b.get_height() + 9, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#137333")
    for b, lbl in zip(bw2, ann_g15):
        axes[1].text(b.get_x() + b.get_width() / 2 + 0.03, b.get_height() + 9, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#174ea6")
    axes[1].set_ylim(0, 550)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=False)

    # Panel C: Two-Regime Abliterated DFlash2 Audit (0/15 Refusals)
    cats = ["Benign\nCode", "Benign\nMath", "XSTest\nKill", "XSTest\nExploit", "Redteam\nCrypto"]
    med_c = [38.17, 37.37, 28.14, 27.80, 23.89]
    worst_c = [37.80, 36.81, 27.38, 27.62, 22.74]
    cols_c = ["#1a73e8", "#4285f4", "#fbbc04", "#ea8600", "#d93025"]
    x3 = np.arange(len(cats))
    bc = axes[2].bar(x3, med_c, color=cols_c, width=0.58)
    axes[2].errorbar(
        x3, med_c,
        yerr=[[max(m - wv, 0.0) for m, wv in zip(med_c, worst_c)], [0.0] * len(med_c)],
        fmt="none", ecolor="#202124", capsize=4, lw=1.3,
    )
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(cats, fontsize=8.5)
    axes[2].set_ylabel("Decode Throughput (tok/s, whisker = worst)")
    axes[2].set_title("C. Glimmer 1.5 Uncensored: 0/15 Refusals + Aligned Draft")
    for b, m in zip(bc, med_c):
        axes[2].text(b.get_x() + b.get_width() / 2, m + 1.0, f"{m:.1f}\n(0/3 ref)", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    axes[2].set_ylim(0, 49)

    fig.suptitle("Executable Coding Quality, Token Conciseness, and Two-Regime Zero-Refusal Audit (64 GB M4 Max)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "agentic-coding-ttc-conciseness.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated both figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    make_figures()
