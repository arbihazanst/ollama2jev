#!/usr/bin/env python3

import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 20261221
BOOTSTRAPS = 10000
METHODS = ["Z0", "Z1", "Z5"]

MODELS = [
    "qwen3.5:0.8b",
    "qwen3.5:2b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "qwen3.8:latest",
    "llama3.2:1b",
    "llama3.2:3b",
    "gemma4:e2b",
    "gemma4:e4b",
    "granite4.2:3b",
    "granite4.2:8b",
]

COLORS = {
    "Z0": "#8B98A5",
    "Z1": "#009E73",
    "Z5": "#0072B2",
}

SCOPES = {
    "reduced": ("parallel4_reduced600/merged", "reduced600", 600),
    "remaining": ("parallel4_remaining1752/merged", "remaining1752", 1752),
    "full": ("parallel4_remaining1752/full_merged", "full2352", 2352),
}

parser = argparse.ArgumentParser()
parser.add_argument("--scope", choices=SCOPES, required=True)
parser.add_argument(
    "--dataset-dir",
    type=Path,
    default=Path.home() / "opendecisions_external",
)
args = parser.parse_args()

relative, scope_name, N = SCOPES[args.scope]

ROOT = args.dataset_dir
SOURCE = ROOT / "results" / relative
OUT = Path(__file__).resolve().parent / "analysis" / scope_name

for name in ["tables", "statistics", "diagnostics", "figures", "latex"]:
    (OUT / name).mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def save_table(df, name, folder="tables"):
    df.to_csv(OUT / folder / f"{name}.csv", index=False)

def save_fig(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(
        OUT / "figures" / f"{name}.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("FIGURE:", name, flush=True)

def wilson(k, n):
    if not n:
        return np.nan, np.nan
    return proportion_confint(k, n, alpha=0.05, method="wilson")

def number(x):
    try:
        x = float(x)
        return x if math.isfinite(x) and x >= 0 else np.nan
    except (TypeError, ValueError):
        return np.nan

def group_key(task):
    g = task.get("group")
    if g is None or g == "":
        return "task:" + task["id"]
    return "group:" + json.dumps(g, sort_keys=True, ensure_ascii=False)

def bootstrap_difference(delta, groups):
    rng = np.random.default_rng(SEED)
    grouped = pd.DataFrame({
        "delta": delta,
        "group": groups,
    }).groupby("group")["delta"].agg(["sum", "count"])

    sums = grouped["sum"].to_numpy()
    counts = grouped["count"].to_numpy()
    ng = len(grouped)

    values = []
    for start in range(0, BOOTSTRAPS, 250):
        size = min(250, BOOTSTRAPS - start)
        idx = rng.integers(0, ng, size=(size, ng))
        values.extend(
            sums[idx].sum(axis=1) /
            counts[idx].sum(axis=1)
        )

    return np.quantile(values, [0.025, 0.975])

print("===== E6 ANALYSIS =====", flush=True)
print("SCOPE:", args.scope)
print("SOURCE:", SOURCE)
print("OUTPUT:", OUT)

# ---------------------------------------------------
# A0. Validate input data and frozen task identities
# ---------------------------------------------------

tasks = read_jsonl(ROOT / "opendecisions.jsonl")
task_map = {t["id"]: t for t in tasks}

assert len(tasks) == len(task_map) == 2352

frozen = json.loads(
    (ROOT / "results/parallel4_reduced600/sample_manifest.json").read_text()
)

reduced_ids = set(frozen["task_ids"])
assert len(reduced_ids) == 600
assert reduced_ids <= set(task_map)
assert frozen["dataset_sha256"] == sha(ROOT / "opendecisions.jsonl")

if args.scope == "reduced":
    expected_ids = reduced_ids
elif args.scope == "remaining":
    expected_ids = set(task_map) - reduced_ids
else:
    expected_ids = set(task_map)

assert len(expected_ids) == N

complete = json.loads((SOURCE / "complete.json").read_text())
assert complete["records"] == N * 33
assert complete["files"] == 33

expected_files = {
    f"{method}_{model.replace(':', '-')}.jsonl"
    for method in METHODS
    for model in MODELS
}

assert {p.name for p in SOURCE.glob("*.jsonl")} == expected_files

records = []
hashes = {}
probability_records = []
missing_records = []

for method in METHODS:
    for model in MODELS:
        path = SOURCE / f"{method}_{model.replace(':', '-')}.jsonl"
        rows = read_jsonl(path)
        hashes[path.name] = sha(path)

        assert len(rows) == N, path
        assert {r["id"] for r in rows} == expected_ids, path

        for r in rows:
            t = task_map[r["id"]]

            assert r["model"] == model
            assert r["method"] == method
            assert isinstance(r["correct"], bool)
            assert str(r["expected"]) == str(t["expected"]), (
                r["id"], model, method,
                r["expected"], t["expected"]
            )
            assert not r["correct"] or r["status"] == "ok"

            valid = r["status"] == "ok"

            if valid:
                assert str(r["prediction"]) in {
                    str(label) for label in t["labels"]
                }, r["id"]

                assert r["correct"] == (
                    str(r["prediction"]) == str(t["expected"])
                ), (r["id"], model, method)

            records.append({
                "id": r["id"],
                "model": model,
                "method": method,
                "correct": int(r["correct"]),
                "valid": int(valid),
                "status": r["status"],
                "prediction": (
                    str(r["prediction"])
                    if r.get("prediction") is not None
                    else None
                ),
                "expected": str(t["expected"]),
                "question_type": t["question"]["type"],
                "family": t.get("family"),
                "tier": t.get("tier"),
                "language": t.get("language"),
                "label_source": t.get("label_source"),
                "topic": t.get("topic"),
                "use_case": t.get("use_case"),
                "cluster": group_key(t),
                "option_count": len(t["labels"]),
                "latency_s": number(r.get("latency_s")),
                "input_tokens": number(r.get("input_tokens")),
                "output_tokens": number(r.get("output_tokens")),
                "has_exact_probs": t.get("target_probs") is not None,
                "missing_label_count": len(r.get("missing_labels") or []),
            })

            if method in ("Z1", "Z5"):
                probability_records.append({
                    "id": r["id"],
                    "model": model,
                    "method": method,
                    "status": r["status"],
                    "probabilities": r.get("probabilities"),
                    "prediction": (
                        str(r["prediction"])
                        if r.get("prediction") is not None
                        else None
                    ),
                    "correct": r["correct"],
                    "expected": str(t["expected"]),
                    "labels": [str(x) for x in t["labels"]],
                    "target_probs": t.get("target_probs"),
                    "question_type": t["question"]["type"],
                })

            if method == "Z5" and not valid:
                missing_records.append({
                    "id": r["id"],
                    "model": model,
                    "status": r["status"],
                    "question_type": t["question"]["type"],
                    "option_count": len(t["labels"]),
                    "missing_labels": json.dumps(r.get("missing_labels")),
                    "generated_text": r.get("generated_text"),
                    "top_logprobs": json.dumps(r.get("top_logprobs")),
                })

df = pd.DataFrame(records)

assert len(df) == N * 33
assert not df.duplicated(["id", "model", "method"]).any()

save_table(df, "validated_decisions", "diagnostics")
save_table(pd.DataFrame(missing_records), "z5_incomplete_details", "diagnostics")

with (OUT / "diagnostics/probability_records.jsonl").open("w") as f:
    for r in probability_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("VALIDATION PASS:", len(df), "records", flush=True)

# ---------------------------------------------------
# A1. Overall accuracy and reliability
# ---------------------------------------------------

def summarize(frame):
    n = len(frame)
    k = int(frame.correct.sum())
    valid = int(frame.valid.sum())
    low, high = wilson(k, n)

    return {
        "n": n,
        "correct": k,
        "valid": valid,
        "strict_accuracy": k / n,
        "ci_low": low,
        "ci_high": high,
        "coverage": valid / n,
        "conditional_accuracy": k / valid if valid else np.nan,
        "invalid": int((frame.status == "invalid").sum()),
        "incomplete": int((frame.status == "incomplete").sum()),
        "error": int((frame.status == "error").sum()),
        "status_counts": json.dumps(dict(Counter(frame.status))),
    }

def summarize_by(keys):
    output = []
    for values, frame in df.groupby(keys, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        output.append({
            **dict(zip(keys, values)),
            **summarize(frame),
        })
    return pd.DataFrame(output)

overall = summarize_by(["model", "method"])
aggregate = summarize_by(["method"])

save_table(overall, "A1_overall_performance")
save_table(aggregate, "A1_aggregate_performance")

# ---------------------------------------------------
# A2, A9-A12. Subgroup performance
# ---------------------------------------------------

for field in [
    "question_type", "tier", "label_source",
    "language", "family", "topic", "use_case",
    "option_count", "has_exact_probs",
]:
    save_table(
        summarize_by(["model", "method", field]),
        f"subgroup_{field}",
    )

types = summarize_by(["model", "method", "question_type"])

macro_type = (
    types.groupby(["model", "method"])["strict_accuracy"]
    .mean()
    .reset_index(name="macro_type_accuracy")
)

save_table(macro_type, "A2_macro_type_accuracy")

# ---------------------------------------------------
# A3-A4. Paired comparisons and transitions
# ---------------------------------------------------

comparisons = []

for model in MODELS:
    frame = df[df.model == model]

    paired = frame.pivot(
        index="id", columns="method", values="correct"
    ).sort_index()

    groups = [group_key(task_map[i]) for i in paired.index]

    for proposed, baseline in [
        ("Z5", "Z0"), ("Z5", "Z1"), ("Z1", "Z0")
    ]:
        a = paired[proposed].to_numpy()
        b = paired[baseline].to_numpy()

        recovered = int(((a == 1) & (b == 0)).sum())
        regressed = int(((a == 0) & (b == 1)).sum())
        preserved = int(((a == 1) & (b == 1)).sum())
        unresolved = int(((a == 0) & (b == 0)).sum())

        discordant = recovered + regressed

        p = (
            binomtest(recovered, discordant, 0.5).pvalue
            if discordant else 1.0
        )

        lo, hi = bootstrap_difference(a - b, groups)

        comparisons.append({
            "model": model,
            "proposed": proposed,
            "baseline": baseline,
            "n": len(a),
            "preserved": preserved,
            "recovered": recovered,
            "regressed": regressed,
            "unresolved": unresolved,
            "delta_accuracy": float((a - b).mean()),
            "ci_low": lo,
            "ci_high": hi,
            "p_mcnemar": p,
            "primary": proposed == "Z5",
            "clusters": len(set(groups)),
        })

tests = pd.DataFrame(comparisons)
tests["p_holm"] = np.nan

for primary in [True, False]:
    mask = tests.primary == primary
    tests.loc[mask, "p_holm"] = multipletests(
        tests.loc[mask, "p_mcnemar"],
        method="holm",
    )[1]

tests["significant_holm"] = tests.p_holm < 0.05

save_table(tests, "A3_paired_comparisons", "statistics")

# ---------------------------------------------------
# A5. Latency and token efficiency
# ---------------------------------------------------

efficiency = []

for (model, method), frame in df.groupby(["model", "method"]):
    lat = frame.latency_s.dropna()
    measured = frame[frame.latency_s.notna()]
    total = lat.sum()

    efficiency.append({
        "model": model,
        "method": method,
        "n": len(frame),
        "latency_n": len(lat),
        "latency_median_s": lat.median(),
        "latency_mean_s": lat.mean(),
        "latency_p25_s": lat.quantile(0.25),
        "latency_p75_s": lat.quantile(0.75),
        "latency_p95_s": lat.quantile(0.95),
        "latency_total_s": total,
        "correct_per_request_second":
            measured.correct.sum() / total if total > 0 else np.nan,
        "input_tokens_n": frame.input_tokens.count(),
        "output_tokens_n": frame.output_tokens.count(),
        "input_tokens_mean": frame.input_tokens.mean(),
        "output_tokens_mean": frame.output_tokens.mean(),
    })

eff = pd.DataFrame(efficiency)
save_table(eff, "A5_efficiency")

# ---------------------------------------------------
# A6. Probability extraction diagnostics
# ---------------------------------------------------

z5 = df[df.method == "Z5"]

audit = (
    z5.groupby(["model", "question_type", "option_count"])
    .agg(
        n=("id", "size"),
        valid=("valid", "sum"),
        missing_labels=("missing_label_count", "sum"),
    )
    .reset_index()
)

audit["coverage"] = audit.valid / audit.n
audit["incomplete_or_failed"] = audit.n - audit.valid

save_table(audit, "A6_extraction_audit", "diagnostics")

# ---------------------------------------------------
# Publication figures
# ---------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(MODELS))
width = 0.25

for j, method in enumerate(METHODS):
    v = overall[overall.method == method].set_index("model").loc[MODELS]
    y = v.strict_accuracy.to_numpy() * 100

    ax.bar(
        x + (j - 1) * width, y, width,
        label=method, color=COLORS[method],
        yerr=[
            (v.strict_accuracy - v.ci_low) * 100,
            (v.ci_high - v.strict_accuracy) * 100,
        ],
        capsize=2,
        error_kw={"linewidth": 0.7},
    )

ax.set_xticks(x, MODELS, rotation=45, ha="right")
ax.set_ylabel("Strict accuracy (%)")
ax.set_ylim(0, 105)
ax.legend(ncol=3)
save_fig(fig, "F01_overall_accuracy")

fig, ax = plt.subplots(figsize=(5, 6))
matrix = overall.pivot(
    index="model", columns="method", values="strict_accuracy"
).loc[MODELS, METHODS] * 100

sns.heatmap(
    matrix, annot=True, fmt=".1f",
    cmap="YlGnBu", vmin=0, vmax=100,
    cbar_kws={"label": "Strict accuracy (%)"},
    ax=ax,
)
ax.set_xlabel("")
ax.set_ylabel("")
save_fig(fig, "F02_accuracy_heatmap")

fig, ax = plt.subplots(figsize=(7, 6))
y = np.arange(len(MODELS))

for baseline, offset, color in [
    ("Z0", -0.15, COLORS["Z0"]),
    ("Z1", 0.15, COLORS["Z1"]),
]:
    v = tests[
        (tests.proposed == "Z5") &
        (tests.baseline == baseline)
    ].set_index("model").loc[MODELS]

    ax.errorbar(
        v.delta_accuracy * 100, y + offset,
        xerr=[
            (v.delta_accuracy - v.ci_low).clip(lower=0) * 100,
            (v.ci_high - v.delta_accuracy).clip(lower=0) * 100,
        ],
        fmt="o", capsize=3,
        color=color, label=f"Z5 vs {baseline}",
    )

ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(y, MODELS)
ax.invert_yaxis()
ax.set_xlabel("Accuracy difference (percentage points)")
ax.legend()
save_fig(fig, "F03_paired_accuracy_forest")

fig, ax = plt.subplots(figsize=(9, 6))
matrix = types.pivot(
    index="model",
    columns=["question_type", "method"],
    values="strict_accuracy",
).loc[MODELS] * 100

matrix = matrix.reindex(columns=pd.MultiIndex.from_product(
    [["choice", "noul", "score"], METHODS]
))

matrix.columns = [f"{a}\n{b}" for a, b in matrix.columns]

sns.heatmap(
    matrix, annot=True, fmt=".1f",
    cmap="YlGnBu", vmin=0, vmax=100,
    cbar_kws={"label": "Strict accuracy (%)"},
    ax=ax,
)
ax.set_xlabel("")
ax.set_ylabel("")
save_fig(fig, "F04_task_type_heatmap")

fig, ax = plt.subplots(figsize=(7, 5))
plot = overall.merge(eff, on=["model", "method"])

for method in METHODS:
    v = plot[plot.method == method]
    ax.scatter(
        v.latency_median_s,
        v.strict_accuracy * 100,
        color=COLORS[method],
        label=method,
        s=40,
    )

ax.set_xscale("log")
ax.set_xlabel("Median end-to-end latency (s)")
ax.set_ylabel("Strict accuracy (%)")
ax.legend()
save_fig(fig, "F05_accuracy_latency")

fig, ax = plt.subplots(figsize=(10, 5))

for j, method in enumerate(METHODS):
    v = overall[overall.method == method].set_index("model").loc[MODELS]
    ax.bar(
        x + (j - 1) * width,
        (1 - v.coverage) * 100,
        width,
        color=COLORS[method],
        label=method,
    )

ax.set_xticks(x, MODELS, rotation=45, ha="right")
ax.set_ylabel("Unsuccessful decisions (%)")
ax.legend()
save_fig(fig, "F06_decision_failures")

fig, ax = plt.subplots(figsize=(8, 6))

v = tests[
    (tests.proposed == "Z5") &
    (tests.baseline == "Z0")
].set_index("model").loc[MODELS]

ax.barh(y, v.recovered, color="#009E73", label="Recovered")
ax.barh(y, -v.regressed, color="#D55E00", label="Regressed")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y, MODELS)
ax.invert_yaxis()
ax.set_xlabel("Number of paired decisions")
ax.legend()
save_fig(fig, "F07_recovery_regression")

fig, ax = plt.subplots(figsize=(6, 4))

sizes = [0.8, 2, 4, 9]
qwen = [f"qwen3.5:{p:g}b" for p in sizes]

for method in METHODS:
    v = overall[overall.method == method].set_index("model").loc[qwen]
    ax.plot(
        sizes, v.strict_accuracy * 100,
        marker="o", color=COLORS[method],
        label=method,
    )

ax.set_xscale("log")
ax.set_xticks(sizes, [str(p) for p in sizes])
ax.set_xlabel("Qwen3.5 parameters (billions)")
ax.set_ylabel("Strict accuracy (%)")
ax.legend()
save_fig(fig, "F08_qwen_scaling")

# ---------------------------------------------------
# LaTeX tables
# ---------------------------------------------------

accuracy_table = overall.pivot(
    index="model", columns="method", values="strict_accuracy"
).loc[MODELS, METHODS] * 100

accuracy_table["Z5-Z0"] = accuracy_table.Z5 - accuracy_table.Z0
accuracy_table["Z5-Z1"] = accuracy_table.Z5 - accuracy_table.Z1

(OUT / "latex/overall_accuracy.tex").write_text(
    accuracy_table.to_latex(float_format="%.2f", escape=True)
)

# ---------------------------------------------------
# Reproducibility manifest
# ---------------------------------------------------

manifest = {
    "scope": args.scope,
    "task_count": N,
    "record_count": len(df),
    "source": str(SOURCE),
    "dataset_sha256": sha(ROOT / "opendecisions.jsonl"),
    "analysis_script_sha256": sha(Path(__file__)),
    "input_file_hashes": hashes,
    "bootstrap_iterations": BOOTSTRAPS,
    "bootstrap_unit": "task group or individual task",
    "seed": SEED,
    "confidence_level": 0.95,
    "primary_test_family": 22,
    "secondary_test_family": 11,
    "exact_probability_tasks": sum(
        task_map[i].get("target_probs") is not None
        for i in expected_ids
    ),
    "created_utc": datetime.now(timezone.utc).isoformat(),
}

(OUT / "analysis_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n===== AGGREGATE PERFORMANCE =====")
print(aggregate.to_string(index=False))

print("\n===== MODEL ACCURACY (%) =====")
print(accuracy_table.round(2).to_string())

print("\n===== PRIMARY PAIRED TESTS =====")
print(tests[tests.primary][[
    "model", "baseline", "recovered", "regressed",
    "delta_accuracy", "ci_low", "ci_high", "p_holm",
]].to_string(index=False))

print("\n===== EXACT PROBABILITY SCHEMA =====")

exact = [
    task_map[i] for i in sorted(expected_ids)
    if task_map[i].get("target_probs") is not None
]

print("Exact probability tasks:", len(exact))

for t in exact[:3]:
    print(json.dumps({
        "id": t["id"],
        "labels": t["labels"],
        "expected": t["expected"],
        "target_probs": t["target_probs"],
        "question_type": t["question"]["type"],
    }, ensure_ascii=False, indent=2))

print("\nANALYSIS PASS")
print("OUTPUT:", OUT)
