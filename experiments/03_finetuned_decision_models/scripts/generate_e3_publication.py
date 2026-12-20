#!/usr/bin/env python3
"""Generate publication artifacts from frozen E3 analytical results."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import jinja2

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "consolidated"
OUT = ROOT / "publication"

PDF = OUT / "figures/pdf"
PNG = OUT / "figures/png"
CSV = OUT / "tables/csv"
TEX = OUT / "tables/latex"

for path in [PDF, PNG, CSV, TEX]:
    path.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Verify frozen analytical evidence
# --------------------------------------------------

manifest = DATA / "SHA256SUMS"

verified = 0

for line in manifest.read_text().splitlines():
    digest, name = line.split("  ", 1)
    path = DATA / name

    actual = hashlib.sha256(path.read_bytes()).hexdigest()

    if actual != digest:
        raise RuntimeError(f"Checksum mismatch: {name}")

    verified += 1

assert verified == 32

print(f"Verified {verified} frozen analytical files")


# --------------------------------------------------
# 2. Publication styling
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
})

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GRAY = "#999999"

NAMES = {
    "nemotron-3.5-decision:e3-b8192": "Nemotron 8B",
    "pplx-decider:latest": "PPLX Decider 27B",
    "clef:27b": "Clef 27B",
    "nimble-v3:9b": "Nimble v3 9B",
    "d3:9b": "D3 9B",
    "d3:4b": "D3 4B",
    "d3:2b": "D3 2B",
    "clef-flash:9b": "Clef Flash 9B",
    "pplx-decider-flash:4b": "PPLX Flash 4B",
    "strands-decider:2b-mxfp8": "Strands 2B",
    "d3.1-nano:2b": "D3.1 Nano 2B",
    "d1:2b": "D1 2B",
    "d1:3b": "D1 3B",
    "d1-omni:2b": "D1 Omni 2B",
    "d1-omni:latest": "D1 Omni 600M",
    "kev:4b-mlx-bf16": "KEV 4B",
    "tev1:4b": "TEV1 4B",
    "tev1:0.8b": "TEV1 0.8B",
    "autotrust-jev:9b-nvfp4": "AutoTrust JEV 9B",
    "laya:421m-typed-decisions-mlx-fp16": "Laya 421M",
}


def load_csv(name):
    return pd.read_csv(DATA / name)


def load_json(name):
    return json.loads((DATA / name).read_text())


def label(model):
    return NAMES.get(model, model)


def save_figure(fig, name):
    fig.savefig(
        PDF / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
    )

    fig.savefig(
        PNG / f"{name}.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close(fig)
    print("Figure:", name)


def save_table(df, name, caption):
    df.to_csv(CSV / f"{name}.csv", index=False)

    latex = df.to_latex(
        index=False,
        escape=True,
        float_format="%.4f",
        caption=caption,
        label=f"tab:{name}",
    )

    (TEX / f"{name}.tex").write_text(latex)

    print("Table:", name)


# --------------------------------------------------
# 3. Load consolidated data
# --------------------------------------------------

primary = load_csv("calibration_primary.csv")
matched = load_csv("calibration_matched_choice_noul.csv")
ci = load_csv("cluster_bootstrap_primary.csv")
difficulty = load_csv("difficulty_results.csv")
efficiency = load_csv("hardware_efficiency.csv")
task = load_csv("task_level_results.csv")
registry = pd.DataFrame(load_json("model_registry.json"))

assert len(primary) == 20
assert len(matched) == 20
assert len(ci) == 20
assert len(task) == 4620
assert primary["successful"].sum() == 4602
assert matched["successful"].sum() == 4260

ci = ci.sort_values(
    ["accuracy", "model"],
    ascending=[False, True],
).reset_index(drop=True)

order = ci["model"].tolist()

task["strict_correct"] = (
    task["status"].eq("ok")
    & task["correct"].astype(str).str.lower().isin(
        ["true", "1", "1.0"]
    )
).astype(int)

primitive = (
    task.groupby(["model", "primitive"])["strict_correct"]
    .agg(["sum", "count", "mean"])
    .reset_index()
)

assert len(primitive) == 60

primitive_matrix = (
    primitive.pivot(
        index="model",
        columns="primitive",
        values="mean",
    )
    .reindex(index=order, columns=["choice", "noul", "score"])
    * 100
)


# --------------------------------------------------
# F1. Accuracy with cluster-bootstrap intervals
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7.1, 6.4))

y = np.arange(len(ci))
acc = ci["accuracy"].to_numpy() * 100

low = ci["cluster_ci_low"].to_numpy() * 100
high = ci["cluster_ci_high"].to_numpy() * 100

ax.errorbar(
    acc,
    y,
    xerr=np.vstack([acc-low, high-acc]),
    fmt="o",
    markersize=4.5,
    color=BLUE,
    ecolor=BLUE,
    elinewidth=1.2,
    capsize=2.5,
)

ax.set_yticks(y, [label(m) for m in order])
ax.invert_yaxis()
ax.set_xlim(40, 103)
ax.set_xlabel("Strict accuracy (%)")
ax.grid(axis="x", alpha=0.2)

for i, value in enumerate(acc):
    ax.text(
        102, i, f"{value:.2f}",
        ha="right", va="center", fontsize=7.5,
    )

fig.tight_layout()

save_figure(fig, "F1_accuracy_cluster_ci")


# --------------------------------------------------
# F2. Pairwise significance matrix
# --------------------------------------------------

pairs = load_csv("pairwise_mcnemar_primary.csv")
assert len(pairs) == 190

matrix = pd.DataFrame(
    np.zeros((20, 20)),
    index=order,
    columns=order,
)

for r in pairs.itertuples():

    if r.p_holm >= 0.05:
        continue

    if r.difference_b_minus_a_pp > 0:
        matrix.loc[r.model_a, r.model_b] = -1
        matrix.loc[r.model_b, r.model_a] = 1

    elif r.difference_b_minus_a_pp < 0:
        matrix.loc[r.model_a, r.model_b] = 1
        matrix.loc[r.model_b, r.model_a] = -1

fig, ax = plt.subplots(figsize=(7.5, 7.0))

sns.heatmap(
    matrix,
    mask=np.eye(20, dtype=bool),
    cmap=ListedColormap([ORANGE, "#EEEEEE", BLUE]),
    vmin=-1.5,
    vmax=1.5,
    square=True,
    linewidths=0.35,
    linecolor="white",
    cbar=False,
    xticklabels=[label(m) for m in order],
    yticklabels=[label(m) for m in order],
    ax=ax,
)

ax.tick_params(axis="x", rotation=90)
ax.tick_params(axis="y", rotation=0)

ax.legend(
    handles=[
        Patch(color=BLUE, label="Row significantly better"),
        Patch(color="#EEEEEE", label="Not significant"),
        Patch(color=ORANGE, label="Column significantly better"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.28),
    frameon=False,
    ncol=1,
)

save_figure(fig, "F2_pairwise_significance")


# --------------------------------------------------
# F3. Difficulty-specific accuracy
# --------------------------------------------------

difficulty_matrix = (
    difficulty.set_index("model")
    .reindex(order)[[
        "easy_accuracy",
        "original_accuracy",
        "hard_accuracy",
    ]] * 100
)

difficulty_matrix.columns = ["Easy", "Original", "Hard"]
difficulty_matrix.index = [label(m) for m in order]

fig, ax = plt.subplots(figsize=(5.0, 6.8))

sns.heatmap(
    difficulty_matrix,
    annot=True,
    fmt=".1f",
    cmap="viridis",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Strict accuracy (%)"},
    ax=ax,
)

ax.set_ylabel("")
ax.set_xlabel("Benchmark tier")
ax.tick_params(axis="y", rotation=0)

save_figure(fig, "F3_difficulty_heatmap")


# --------------------------------------------------
# F4. Primitive-specific accuracy
# --------------------------------------------------

plot_primitive = primitive_matrix.copy()

plot_primitive.index = [label(m) for m in order]
plot_primitive.columns = ["Choice", "Noul", "Score"]

fig, ax = plt.subplots(figsize=(5.0, 6.8))

sns.heatmap(
    plot_primitive,
    annot=True,
    fmt=".1f",
    cmap="viridis",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Strict accuracy (%)"},
    ax=ax,
)

ax.set_ylabel("")
ax.set_xlabel("Decision primitive")
ax.tick_params(axis="y", rotation=0)

save_figure(fig, "F4_primitive_heatmap")


# --------------------------------------------------
# F5. Matched accuracy versus Brier score
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(6.5, 4.5))

ax.scatter(
    matched["brier"],
    matched["strict_accuracy"] * 100,
    s=35,
    color=BLUE,
    alpha=0.8,
    edgecolors="white",
    linewidths=0.5,
)

highlight = {
    "nemotron-3.5-decision:e3-b8192": (6, 8),
    "pplx-decider:latest": (8, -8),
    "d3:9b": (7, 7),
    "strands-decider:2b-mxfp8": (8, 8),
    "laya:421m-typed-decisions-mlx-fp16": (-65, -10),
    "autotrust-jev:9b-nvfp4": (8, -14),
}

for r in matched.itertuples():

    if r.model not in highlight:
        continue

    ax.annotate(
        label(r.model),
        (r.brier, r.strict_accuracy * 100),
        xytext=highlight[r.model],
        textcoords="offset points",
        fontsize=7.5,
    )

ax.set_xlabel("Brier score (lower is better)")
ax.set_ylabel("Matched accuracy (%)")
ax.set_ylim(48, 97)
ax.grid(alpha=0.2)

fig.tight_layout()

save_figure(fig, "F5_accuracy_brier")


# --------------------------------------------------
# F6. Hardware-specific Pareto frontiers
# --------------------------------------------------

frontiers = load_json("hardware_pareto_frontiers.json")

groups = {
    "Japan_RTX_A6000_CUDA": "RTX A6000: expanded CUDA",
    "MacBook_Air_M5_MLX": "MacBook Air M5: MLX",
    "Original_E3": "Original E3 deployment",
}

for group, title in groups.items():

    subset = efficiency[
        efficiency["hardware_group"] == group
    ]

    for metric in ["warm_p50_ms", "warm_p95_ms"]:

        fig, ax = plt.subplots(figsize=(6.5, 4.5))

        frontier = pd.DataFrame(
            frontiers[group][metric]
        ).sort_values(metric)

        ax.scatter(
            subset[metric],
            subset["accuracy"] * 100,
            color=GRAY,
            s=35,
            zorder=2,
        )

        ax.plot(
            frontier[metric],
            frontier["accuracy"] * 100,
            "-o",
            color=BLUE,
            markersize=5,
            linewidth=1.3,
            zorder=3,
            label="Observed Pareto frontier",
        )

        for i, r in enumerate(frontier.itertuples()):

            x = getattr(r, metric)
            y = r.accuracy * 100

            ax.annotate(
                label(r.model),
                (x, y),
                xytext=(5, 7 if i % 2 == 0 else -13),
                textcoords="offset points",
                fontsize=7.5,
            )

        ax.set_xscale("log")
        ax.set_ylim(48, 98)
        ax.margins(x=0.22)

        latency_name = (
            "P50" if "p50" in metric else "P95"
        )

        ax.set_xlabel(
            f"Warm {latency_name} latency (ms, log scale)"
        )

        ax.set_ylabel("Strict accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="lower right")

        fig.tight_layout()

        save_figure(
            fig,
            f"F6_{group}_{latency_name.lower()}",
        )


# --------------------------------------------------
# F7. D3 scaling
# --------------------------------------------------

d3_models = ["d3:2b", "d3:4b", "d3:9b"]
sizes = [2, 4, 9]

d3 = primary.set_index("model").loc[d3_models]
d3_eff = efficiency.set_index("model").loc[d3_models]

metrics = [
    ("accuracy", d3["strict_accuracy"] * 100,
     "Strict accuracy (%)"),
    ("brier", d3["brier"], "Brier score"),
    ("nll", d3["nll"], "Negative log-likelihood"),
    ("latency", d3_eff["warm_p50_ms"],
     "Warm P50 latency (ms)"),
]

for name, values, ylabel in metrics:

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    ax.plot(
        sizes,
        values,
        "-o",
        color=BLUE,
        markersize=5,
        linewidth=1.5,
    )

    ax.set_xticks(sizes, ["2B", "4B", "9B"])
    ax.set_xlabel("D3 checkpoint size")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.margins(y=0.2)

    fig.tight_layout()

    save_figure(fig, f"F7_d3_scaling_{name}")


# --------------------------------------------------
# F8. Deployment failure taxonomy
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.axis("off")

categories = [
    (
        "Context capacity",
        "Laya 421M",
        "37 requests at reported context limit",
        "Document saturation and matched subsets",
    ),
    (
        "Runtime configuration",
        "Nemotron 8B",
        "Physical batch-size rejection",
        "Increase batch size; adjust context allocation",
    ),
    (
        "Interface expressivity",
        "AutoTrust JEV 9B",
        "18 Score requests rejected",
        "Report coverage and matched Choice-Noul results",
    ),
]

for i, (category, model, issue, action) in enumerate(categories):

    y = 0.84 - i * 0.30

    ax.text(
        0.02, y, category,
        fontsize=11,
        weight="bold",
        color=BLUE,
        transform=ax.transAxes,
    )

    ax.text(
        0.02, y-0.07, model,
        fontsize=9,
        transform=ax.transAxes,
    )

    ax.text(
        0.40, y, issue,
        fontsize=9,
        transform=ax.transAxes,
    )

    ax.text(
        0.40, y-0.09, action,
        fontsize=8,
        color="#444444",
        wrap=True,
        transform=ax.transAxes,
    )

    if i < 2:
        ax.plot(
            [0.02, 0.98],
            [y-0.17, y-0.17],
            color="#CCCCCC",
            linewidth=0.7,
            transform=ax.transAxes,
        )

save_figure(fig, "F8_deployment_taxonomy")


# --------------------------------------------------
# T1. Checkpoint inventory and deployment group
# --------------------------------------------------

t1 = registry[[
    "model", "source", "unique_tasks",
    "successful", "errors", "invalid",
]].merge(
    efficiency[["model", "hardware_group"]],
    on="model",
    validate="one_to_one",
)

t1["model"] = t1["model"].map(label)

save_table(
    t1,
    "T1_checkpoint_inventory",
    "Native checkpoint inventory and deployment groups.",
)


# --------------------------------------------------
# T2. Accuracy, uncertainty and calibration
# --------------------------------------------------

t2 = primary.merge(
    ci[["model", "cluster_ci_low", "cluster_ci_high"]],
    on="model",
    validate="one_to_one",
)

t2 = t2.sort_values(
    "strict_accuracy", ascending=False
)

t2["model"] = t2["model"].map(label)

for col in [
    "strict_accuracy",
    "coverage",
    "cluster_ci_low",
    "cluster_ci_high",
]:
    t2[col] *= 100

t2 = t2[[
    "model", "correct", "successful",
    "strict_accuracy", "coverage",
    "cluster_ci_low", "cluster_ci_high",
    "probability_valid_n", "brier", "ece10", "nll",
]]

save_table(
    t2,
    "T2_accuracy_calibration",
    "Strict accuracy, coverage, cluster-bootstrap "
    "intervals, and successful-response calibration.",
)


# --------------------------------------------------
# T3. Primitive-specific accuracy
# --------------------------------------------------

t3 = primitive_matrix.copy()
t3.index = [label(m) for m in order]
t3.index.name = "Checkpoint"

save_table(
    t3.reset_index(),
    "T3_primitive_accuracy",
    "Strict accuracy by decision primitive (percent).",
)


# --------------------------------------------------
# T4. Difficulty-specific accuracy
# --------------------------------------------------

t4 = difficulty_matrix.copy()
t4.index.name = "Checkpoint"

save_table(
    t4.reset_index(),
    "T4_difficulty_accuracy",
    "Strict accuracy by benchmark tier (percent).",
)


# --------------------------------------------------
# T5. Hardware efficiency
# --------------------------------------------------

t5 = efficiency.copy()

t5["accuracy"] *= 100
t5["coverage"] *= 100
t5["model"] = t5["model"].map(label)

save_table(
    t5,
    "T5_hardware_efficiency",
    "Observed deployment efficiency by hardware group.",
)


# --------------------------------------------------
# T6. Statistical sensitivity
# --------------------------------------------------

sensitivity = load_json(
    "cluster_sensitivity_overview.json"
)["populations"]

t6 = pd.DataFrame([
    {
        "Population": population,
        "Tasks": r["tasks"],
        "Clusters": r["clusters"],
        "Task-level significant": r["task_significant_pairs"],
        "Cluster-level significant": r["cluster_significant_pairs"],
        "Unchanged": r["unchanged_significance"],
        "Changed": r["changed_significance"],
        "Leader significant": r["leader_significant_comparisons"],
    }
    for population, r in sensitivity.items()
])

save_table(
    t6,
    "T6_statistical_sensitivity",
    "Robustness of pairwise significance decisions "
    "under scenario-level dependence.",
)


# --------------------------------------------------
# 4. Reproducibility metadata
# --------------------------------------------------

versions = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "pandas": pd.__version__,
    "matplotlib": matplotlib.__version__,
    "seaborn": sns.__version__,
    "jinja2": jinja2.__version__,
}

(OUT / "environment.json").write_text(
    json.dumps(versions, indent=2) + "\n"
)

(OUT / "requirements.txt").write_text(
    "\n".join(
        f"{k}=={v}"
        for k, v in versions.items()
        if k != "python"
    ) + "\n"
)

(OUT / "README.md").write_text(
    """# E3 Publication Artifacts

Generated from the frozen consolidated E3 results.

## Reproduce

From the repository root:

```bash
python experiments/03_finetuned_decision_models/scripts/generate_e3_publication.py

```

## Outputs

- figures/pdf: vector PDF figures
- figures/png: 600 DPI PNG figures
- tables/csv: machine-readable tables
- tables/latex: LaTeX tables using booktabs
- environment.json: package versions
- requirements.txt: pinned dependencies

F6 contains separate hardware and latency panels.
F7 contains separate D3 scaling panels.

Accuracy uses the strict task denominator.
Calibration excludes unsuccessful responses.
Matched calibration uses the common 213 Choice-Noul tasks.
Confidence intervals are pointwise cluster-bootstrap intervals.
Latency frontiers are descriptive and deployment-specific.
F8 is a qualitative synthesis of deployment audits.
"""
)

publication_files = sorted(
    p for p in OUT.rglob("*")
    if p.is_file() and p.name != "SHA256SUMS"
)

(OUT / "SHA256SUMS").write_text(
    "\n".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
        f"{p.relative_to(OUT).as_posix()}"
        for p in publication_files
    ) + "\n"
)

print("\n=== PUBLICATION SUMMARY ===")
print("PDF figures:", len(list(PDF.glob("*.pdf"))))
print("PNG figures:", len(list(PNG.glob("*.png"))))
print("CSV tables:", len(list(CSV.glob("*.csv"))))
print("LaTeX tables:", len(list(TEX.glob("*.tex"))))
print("Files fingerprinted:", len(publication_files))
print("Output:", OUT)

print("\nALL PUBLICATION ARTIFACTS GENERATED")
