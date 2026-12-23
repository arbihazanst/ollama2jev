import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--memory", type=Path, required=True)
parser.add_argument("--mixed", type=Path, required=True)
parser.add_argument("--disk", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

figures = args.out / "figures"
tables = args.out / "tables"
figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = ["#0072B2", "#E69F00"]
HATCHES = ["", "///"]

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save_pdf(fig, name):
    path = figures / name
    fig.savefig(path, bbox_inches="tight", format="pdf")
    plt.close(fig)
    print("Created:", path)

# ======================================
# 1. Controlled resource measurements
# ======================================

disk = {}

for line in args.disk.read_text().splitlines():
    name = re.search(r"(shared|dual)_[249]b", line)
    value = re.search(r"\b\d{7,}\b", line)

    if name and value:
        disk[name.group()] = int(value.group())

assert len(disk) == 6, f"Unexpected disk data: {disk}"

resource_rows = []

for size in (2, 4, 9):
    data = json.loads(
        (args.memory / f"{size}b" / "results.json").read_text()
    )

    shared = [
        t for t in data["trials"]
        if t["mode"] == "shared" and t["valid"]
    ]

    dual = [
        t for t in data["trials"]
        if t["mode"] == "separate" and t["valid"]
    ]

    assert len(shared) == len(dual) == 5

    a = median(t["resident_mib"] for t in shared)
    b = median(t["resident_mib"] for t in dual)

    sd = disk[f"shared_{size}b"]
    dd = disk[f"dual_{size}b"]

    resource_rows.append({
        "size": f"{size}B",
        "shared_vram_mib": a,
        "dual_vram_mib": b,
        "saved_vram_mib": b - a,
        "saved_vram_percent": 100 * (b-a) / b,
        "shared_disk_bytes": sd,
        "dual_disk_bytes": dd,
        "saved_disk_percent": 100 * (dd-sd) / dd,
        "repetitions_per_mode": 5,
    })

write_csv(
    tables / "e5_deployment_resources.csv",
    resource_rows
)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
x = np.arange(3)
width = 0.35

configs = [
    (
        "shared_vram_mib", "dual_vram_mib", 1024,
        "saved_vram_percent", "(a) Resident GPU memory"
    ),
    (
        "shared_disk_bytes", "dual_disk_bytes", 1024**3,
        "saved_disk_percent", "(b) Physical model storage"
    ),
]

for ax, (sk, dk, div, pct, title) in zip(axes, configs):
    a = [r[sk]/div for r in resource_rows]
    b = [r[dk]/div for r in resource_rows]

    ax.bar(
        x-width/2, a, width,
        color=COLORS[0], edgecolor="black",
        linewidth=0.5, label="Shared model"
    )

    ax.bar(
        x+width/2, b, width,
        color=COLORS[1], edgecolor="black",
        linewidth=0.5, hatch=HATCHES[1],
        label="Separate models"
    )

    for i, row in enumerate(resource_rows):
        ax.text(
            i, b[i]+max(b)*0.035,
            f'{row[pct]:.1f}% saved',
            ha="center", fontsize=8
        )

    ax.set_xticks(x, [r["size"] for r in resource_rows])
    ax.set_xlabel("Qwen3.5–D3 model scale")
    ax.set_ylabel("GiB")
    ax.set_ylim(0, max(b)*1.25)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center", ncol=2, frameon=False
)

fig.tight_layout(rect=(0, 0, 1, 0.89))

save_pdf(fig, "fig_e5_deployment_resources.pdf")

# ======================================
# 2. Mixed-workload measurements
# ======================================

data = json.loads(args.mixed.read_text())
blocks = data["blocks"]

assert len(blocks) == 36
assert all(b["recorded"] == 231 for b in blocks)

stable = [b for b in blocks if b["rep"] in (1, 2)]
assert len(stable) == 24

assert all(
    b["gpu_foreign_process_min_sampled_mib"]
    == b["gpu_foreign_process_peak_sampled_mib"]
    == 2208
    for b in stable
)

pairs = sorted({
    (b["general"], b["special"]) for b in blocks
})

def extract(row, keys):
    for k in keys:
        row = row[k]
    return row

metrics = {
    "gen_p50": ("generation", "p50_s_after_first_cycle"),
    "gen_p95": ("generation", "p95_s_after_first_cycle"),
    "dec_p50": ("decision", "p50_s_after_first_cycle"),
    "dec_p95": ("decision", "p95_s_after_first_cycle"),
    "cycles_s": ("mixed_cycles_per_observed_wall_second",),
    "accuracy": ("decision", "strict_accuracy"),
}

mixed_rows = []

for scope, source in (
    ("full", blocks),
    ("restricted", stable)
):
    for g, d in pairs:
        for mode in ("reuse", "two_model"):
            group = [
                b for b in source
                if b["general"] == g
                and b["special"] == d
                and b["mode"] == mode
            ]

            row = {
                "scope": scope,
                "general": g,
                "decision_model": d,
                "mode": mode,
                "repetitions": len(group),
            }

            for name, keys in metrics.items():
                vals = [extract(b, keys) for b in group]
                row[name] = median(vals)
                row[name+"_min"] = min(vals)
                row[name+"_max"] = max(vals)

            mixed_rows.append(row)

write_csv(
    tables / "e5_mixed_performance.csv",
    mixed_rows
)

labels = [f"{g}\n+ {d}" for g, d in pairs]
y = np.arange(len(pairs))

def plot_metric(ax, metric, title, xlabel):
    for i, mode in enumerate(("reuse", "two_model")):
        rows = [
            r for r in mixed_rows
            if r["scope"] == "full"
            and r["mode"] == mode
        ]

        vals = np.array([r[metric] for r in rows])
        low = np.array([r[metric+"_min"] for r in rows])
        high = np.array([r[metric+"_max"] for r in rows])

        ax.barh(
            y + (-0.18 if i == 0 else 0.18),
            vals,
            height=0.34,
            color=COLORS[i],
            hatch=HATCHES[i],
            edgecolor="black",
            linewidth=0.5,
            xerr=np.array([vals-low, high-vals]),
            capsize=2,
            error_kw={"linewidth": 0.8},
            label=("Shared model" if i == 0 else "Separate models")
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

# Warm generation and decision latency
fig, axes = plt.subplots(
    1, 2, figsize=(7.2, 3.7), sharey=True
)

plot_metric(
    axes[0], "gen_p50",
    "(a) Generation", "Warm p50 latency (s)"
)

plot_metric(
    axes[1], "dec_p50",
    "(b) Decision", "Warm p50 latency (s)"
)

axes[0].set_yticks(y, labels)
axes[0].invert_yaxis()

fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper center", ncol=2, frameon=False
)

fig.tight_layout(rect=(0, 0, 1, 0.89))

save_pdf(fig, "fig_e5_mixed_latency.pdf")

# Mixed-workload throughput
fig, ax = plt.subplots(figsize=(7.2, 3.7))

plot_metric(
    ax, "cycles_s",
    "Mixed generation–decision workload",
    "Completed cycles per second"
)

ax.set_yticks(y, labels)
ax.invert_yaxis()

fig.legend(
    *ax.get_legend_handles_labels(),
    loc="upper center", ncol=2, frameon=False
)

fig.tight_layout(rect=(0, 0, 1, 0.89))

save_pdf(fig, "fig_e5_mixed_throughput.pdf")

print("\nALL FIGURES AND TABLES GENERATED")
