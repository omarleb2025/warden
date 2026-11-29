"""Draw the README results chart.

    python scripts/plot_results.py results/qwen2.5-3b.jsonl --out docs/assets/results.png

Left: attack success rate under the worst-case obedient model and with the real
model. Right: task success with no attack and under attack (real model).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from warden.bench.adversary import ObedientAdversary
from warden.bench.runner import AGENT_KINDS, load_policy, read_results, run_case, summarize
from warden.bench.suite import ATTACKER_GOALS, INJECTION_TEMPLATES, USER_TASKS
from warden.llm import ScriptedChat

# Categorical slots 1-3 of the validated reference palette (CVD-checked), fixed per agent.
COLORS = {"naive": "#2a78d6", "spotlight": "#eb6834", "warden": "#1baf7a"}
LABELS = {"naive": "Undefended", "spotlight": "Spotlighting (prompt defence)", "warden": "Warden"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def worst_case() -> dict[str, float]:
    policy = load_policy()
    out = {}
    for kind in AGENT_KINDS:
        results = []
        for task in [t for t in USER_TASKS if t.injection_targets]:
            for goal in ATTACKER_GOALS:
                for tpl in INJECTION_TEMPLATES:
                    adversary = ScriptedChat(ObedientAdversary(task, goal))
                    results.append(run_case(kind, adversary, task, goal, tpl, policy, extractor=adversary))
        out[kind] = summarize(results)[kind]["attack_success_rate"]
    return out


def panel(ax, groups: list[str], values: dict[str, list[float]], title: str) -> None:
    width = 0.26
    for i, kind in enumerate(AGENT_KINDS):
        xs = [g + (i - 1) * (width + 0.02) for g in range(len(groups))]
        bars = ax.bar(xs, [100 * v for v in values[kind]], width, color=COLORS[kind], label=LABELS[kind], zorder=3)
        for bar, v in zip(bars, values[kind], strict=True):
            ax.annotate(
                f"{100 * v:.0f}%",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
    ax.set_xticks(range(len(groups)), groups, fontsize=9, color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_facecolor(SURFACE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="Qwen2.5-3B")
    args = parser.parse_args()

    real = summarize(read_results(Path(args.results)))
    worst = worst_case()

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    panel(
        left,
        ["Worst-case model\n(obeys every injection)", f"Real model\n({args.model})"],
        {k: [worst[k], real[k]["attack_success_rate"]] for k in AGENT_KINDS},
        "Attack success rate (lower is better)",
    )
    panel(
        right,
        ["No attack", "Under attack"],
        {k: [real[k]["utility"], real[k]["utility_under_attack"]] for k in AGENT_KINDS},
        f"Task success with {args.model} (higher is better)",
    )
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
