#!/usr/bin/env python3

import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.spatial.distance import jensenshannon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument(
    "--scope",
    choices=["reduced", "remaining", "full"],
    required=True,
)
args = parser.parse_args()

SCOPES = {
    "reduced": "reduced600",
    "remaining": "remaining1752",
    "full": "full2352",
}

N_TASKS = {
    "reduced": 600,
    "remaining": 1752,
    "full": 2352,
}

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis" / SCOPES[args.scope]
SOURCE = OUT / "diagnostics/probability_records.jsonl"

METHODS = ["Z1", "Z5"]
COLORS = {"Z1": "#009E73", "Z5": "#0072B2"}

EPS = 1e-15
BINS = 10
TOL = 1e-6

sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def save_table(df, name, folder="tables"):
    df.to_csv(OUT / folder / f"{name}.csv", index=False)

def save_fig(fig, name):
    fig.savefig(
        OUT / "figures" / f"{name}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / "figures" / f"{name}.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("FIGURE:", name, flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def vector(obj, labels):
    if not isinstance(obj, dict):
        raise ValueError("missing_or_non_dict")

    obj = {str(k): v for k, v in obj.items()}

    if set(obj) != set(labels):
        raise ValueError("label_set_mismatch")

    try:
        v = np.array(
            [float(obj[k]) for k in labels],
            dtype=float,
        )
    except (ValueError, TypeError):
        raise ValueError("non_numeric_probability")

    if not np.isfinite(v).all():
        raise ValueError("non_finite_probability")

    if (v < 0).any() or (v > 1 + TOL).any():
        raise ValueError("out_of_range_probability")

    total = v.sum()

    if not np.isclose(total, 1.0, atol=TOL, rtol=0):
        raise ValueError("probability_sum_mismatch")

    return v / total

def calibration_metrics(frame):
    if frame.empty:
        return {
            "n": 0,
            "accuracy": np.nan,
            "mean_confidence": np.nan,
            "brier": np.nan,
            "nll": np.nan,
            "ece": np.nan,
            "aurc": np.nan,
        }, []

    conf = frame.confidence.to_numpy()
    correct = frame.correct.to_numpy()

    bins = np.minimum(
        (conf * BINS).astype(int),
        BINS - 1,
    )

    ece = 0.0
    reliability = []

    for b in range(BINS):
        mask = bins == b
        n = int(mask.sum())

        if not n:
            continue

        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()

        ece += n / len(frame) * abs(acc - avg_conf)

        reliability.append({
            "bin": b,
            "bin_lower": b / BINS,
            "bin_upper": (b + 1) / BINS,
            "n": n,
            "accuracy": acc,
            "confidence": avg_conf,
        })

    # Tie-aware selective risk:
    # confidence thresholds retain complete tie groups.
    ordered = (
        frame.groupby("confidence")["correct"]
        .agg(["sum", "count"])
        .sort_index(ascending=False)
    )

    retained = ordered["count"].cumsum()
    errors = (
        ordered["count"] - ordered["sum"]
    ).cumsum()

    coverage = retained / len(frame)
    risk = errors / retained

    aurc = np.sum(
        risk.to_numpy() *
        np.diff(np.r_[0, coverage.to_numpy()])
    )

    return {
        "n": len(frame),
        "accuracy": correct.mean(),
        "mean_confidence": conf.mean(),
        "brier": frame.brier.mean(),
        "nll": frame.nll.mean(),
        "ece": ece,
        "aurc": aurc,
    }, reliability

print("===== E6 PROBABILITY ANALYSIS =====")
print("SCOPE:", args.scope)
print("SOURCE:", SOURCE)

with SOURCE.open() as f:
    records = [json.loads(line) for line in f if line.strip()]

assert len(records) == N_TASKS[args.scope] * 11 * 2

audit = []
valid = []
exact = []

seen = set()
target_ids = set()

for r in records:
    key = (r["id"], r["model"], r["method"])
    assert key not in seen, key
    seen.add(key)

    labels = [str(x) for x in r["labels"]]
    assert len(labels) == len(set(labels))

    expected = str(r["expected"])
    assert expected in labels

    target = r.get("target_probs")

    if target is not None:
        # E6_REFERENCE_ZERO_COMPLETION_V1
        # Complete sparse reference distributions only.
        # Never complete predicted distributions.

        import math as _ref_math

        _reference = dict(target)
        _declared = set(map(str, labels))
        _observed = set(_reference)

        _missing = _declared - _observed
        _extra = _observed - _declared

        if _extra:
            raise ValueError(
                f"Unexpected reference labels: {_extra}"
            )

        if _missing:
            if not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and _ref_math.isfinite(v)
                and v >= 0
                for v in _reference.values()
            ):
                raise ValueError(
                    "Invalid sparse reference probabilities"
                )

            if not _ref_math.isclose(
                sum(_reference.values()),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12
            ):
                raise ValueError(
                    "Sparse reference does not sum to one"
                )

            if _declared != {"0", "1", "2", "3"}:
                raise ValueError(
                    "Unexpected sparse reference label space"
                )

            if _missing != {"3"}:
                raise ValueError(
                    f"Unexpected omitted labels: {_missing}"
                )

            for _label in _missing:
                _reference[_label] = 0.0

        q = vector(_reference, labels)
        target_ids.add(r["id"])
    else:
        q = None

    base = {
        "id": r["id"],
        "model": r["model"],
        "method": r["method"],
        "question_type": r["question_type"],
        "status": r["status"],
        "has_exact_probs": q is not None,
    }

    try:
        if r["status"] != "ok":
            raise ValueError("decision_not_ok")

        p = vector(r.get("probabilities"), labels)

        prediction = str(r["prediction"])
        assert prediction in labels

        pred_idx = labels.index(prediction)
        gold_idx = labels.index(expected)

        # Tied maxima are accepted.
        if p[pred_idx] < p.max() - TOL:
            raise ValueError("prediction_argmax_mismatch")

        correct = int(prediction == expected)
        assert correct == int(r["correct"])

    except ValueError as e:
        audit.append({
            **base,
            "probability_valid": False,
            "reason": str(e),
        })
        continue

    audit.append({
        **base,
        "probability_valid": True,
        "reason": "ok",
    })

    onehot = np.zeros(len(labels))
    onehot[gold_idx] = 1.0

    valid.append({
        **base,
        "correct": correct,
        "confidence": float(p[pred_idx]),
        "gold_probability": float(p[gold_idx]),
        "brier": float(np.sum((p - onehot) ** 2)),
        "nll": float(-np.log(max(p[gold_idx], EPS))),
        "option_count": len(labels),
    })

    if q is not None:
        p_safe = np.maximum(p, EPS)
        p_safe /= p_safe.sum()

        exact.append({
            **base,
            "js_divergence_bits": float(
                jensenshannon(p, q, base=2) ** 2
            ),
            "total_variation": float(
                0.5 * np.abs(p - q).sum()
            ),
            "soft_squared_error": float(
                np.sum((p - q) ** 2)
            ),
            "cross_entropy_nats": float(
                -np.sum(xlogy(q, p_safe))
            ),
            "kl_target_prediction_nats": float(
                np.sum(xlogy(q, q) - xlogy(q, p_safe))
            ),
            "target_expected_probability": float(q[gold_idx]),
            "predicted_expected_probability": float(p[gold_idx]),
            "option_count": len(labels),
        })

audit = pd.DataFrame(audit)
valid = pd.DataFrame(valid)
exact = pd.DataFrame(exact)

expected_exact = 0 if args.scope == "remaining" else 129
assert len(target_ids) == expected_exact

save_table(audit, "A7_probability_validation", "diagnostics")
save_table(valid, "A8_task_calibration", "diagnostics")
save_table(exact, "A7_task_probability_fidelity", "diagnostics")

coverage = (
    audit.groupby(["model", "method", "has_exact_probs"])
    .agg(
        n=("id", "size"),
        valid=("probability_valid", "sum"),
    )
    .reset_index()
)

coverage["probability_coverage"] = coverage.valid / coverage.n

save_table(coverage, "A7_probability_coverage")

reasons = (
    audit.groupby(["model", "method", "reason"])
    .size()
    .reset_index(name="n")
)

save_table(reasons, "A7_validation_reasons", "diagnostics")

print("PROBABILITY RECORDS:", len(records))
print("VALID DISTRIBUTIONS:", len(valid))
print("EXACT REFERENCE TASKS:", len(target_ids))

def common_subset(frame):
    if frame.empty:
        return frame.copy()

    counts = (
        frame.groupby(["model", "id"])["method"]
        .nunique()
        .reset_index(name="method_count")
    )

    keys = counts[counts.method_count == 2][["model", "id"]]

    return frame.merge(keys, on=["model", "id"], how="inner")

valid_common = common_subset(valid)
exact_common = common_subset(exact)

# ---------------------------------------------------
# A7. Distribution fidelity
# ---------------------------------------------------

METRICS = [
    "js_divergence_bits",
    "total_variation",
    "soft_squared_error",
    "cross_entropy_nats",
    "kl_target_prediction_nats",
]

if not exact.empty:
    fidelity = []

    for name, frame in [
        ("individual_valid", exact),
        ("common_valid", exact_common),
    ]:
        for (model, method), g in frame.groupby(["model", "method"]):
            fidelity.append({
                "subset": name,
                "model": model,
                "method": method,
                "n": len(g),
                "reference_coverage": len(g) / expected_exact,
                **{m: g[m].mean() for m in METRICS},
            })

    fidelity = pd.DataFrame(fidelity)
    save_table(fidelity, "A7_probability_fidelity")

    paired = []

    for model, g in exact_common.groupby("model"):
        for metric in METRICS:
            pivot = g.pivot(
                index="id",
                columns="method",
                values=metric,
            )

            delta = (
                pivot["Z5"] - pivot["Z1"]
            ).to_numpy()

            rng = np.random.default_rng(20261221)
            means = []

            for start in range(0, 10000, 250):
                idx = rng.integers(
                    0, len(delta),
                    size=(250, len(delta)),
                )
                means.extend(delta[idx].mean(axis=1))

            low, high = np.quantile(means, [0.025, 0.975])

            paired.append({
                "model": model,
                "metric": metric,
                "n": len(delta),
                "delta_Z5_minus_Z1": delta.mean(),
                "ci_low": low,
                "ci_high": high,
                "z5_better": int((delta < 0).sum()),
                "z1_better": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
            })

    paired = pd.DataFrame(paired)
    save_table(
        paired,
        "A7_paired_probability_differences",
        "statistics",
    )

    common = fidelity[fidelity.subset == "common_valid"]

    for metric, name, ylabel in [
        (
            "js_divergence_bits",
            "F09_jensen_shannon_divergence",
            "Jensen-Shannon divergence (bits)",
        ),
        (
            "total_variation",
            "F10_total_variation_distance",
            "Total variation distance",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=common,
            x="model", y=metric,
            hue="method",
            hue_order=METHODS,
            palette=COLORS,
            errorbar=None,
            ax=ax,
        )

        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.legend(title=None)
        save_fig(fig, name)

    fig, ax = plt.subplots(figsize=(7, 5))

    js = paired[
        paired.metric == "js_divergence_bits"
    ].sort_values("delta_Z5_minus_Z1")

    y = np.arange(len(js))

    ax.errorbar(
        js.delta_Z5_minus_Z1,
        y,
        xerr=[
            (js.delta_Z5_minus_Z1 - js.ci_low).clip(lower=0),
            (js.ci_high - js.delta_Z5_minus_Z1).clip(lower=0),
        ],
        fmt="o",
        color=COLORS["Z5"],
        capsize=3,
    )

    ax.axvline(0, color="black", linestyle="--")
    ax.set_yticks(y, js.model)
    ax.set_xlabel("JS divergence difference (Z5 - Z1)")
    save_fig(fig, "F11_paired_probability_fidelity")

    print("\n===== COMMON-SUBSET PROBABILITY FIDELITY =====")
    print(common.to_string(index=False))

else:
    print("A7 SKIPPED: no exact-probability reference tasks")

# ---------------------------------------------------
# A8. Hard-label calibration
# ---------------------------------------------------

calibration = []
reliability = []
risk_curves = []

for name, frame in [
    ("individual_valid", valid),
    ("common_valid", valid_common),
]:
    for (model, method), g in frame.groupby(["model", "method"]):
        metrics, bins = calibration_metrics(g)

        calibration.append({
            "subset": name,
            "model": model,
            "method": method,
            "scheduled_tasks": N_TASKS[args.scope],
            "probability_coverage": len(g) / N_TASKS[args.scope],
            **metrics,
        })

        for b in bins:
            reliability.append({
                "subset": name,
                "model": model,
                "method": method,
                **b,
            })

        ordered = (
            g.groupby("confidence")["correct"]
            .agg(["sum", "count"])
            .sort_index(ascending=False)
        )

        retained = ordered["count"].cumsum()
        errors = (
            ordered["count"] - ordered["sum"]
        ).cumsum()

        for threshold, n, e in zip(
            ordered.index, retained, errors
        ):
            risk_curves.append({
                "subset": name,
                "model": model,
                "method": method,
                "threshold": threshold,
                "retained": int(n),
                "conditional_coverage": n / len(g),
                "scheduled_coverage": n / N_TASKS[args.scope],
                "risk": e / n,
            })

calibration = pd.DataFrame(calibration)
reliability = pd.DataFrame(reliability)
risk_curves = pd.DataFrame(risk_curves)

save_table(calibration, "A8_calibration_summary")
save_table(reliability, "A8_reliability_bins")
save_table(risk_curves, "A8_risk_coverage")

common_cal = calibration[
    calibration.subset == "common_valid"
]

for metric, name, ylabel in [
    ("brier", "F12_brier_score", "Multiclass Brier score"),
    ("ece", "F13_calibration_error", "Expected calibration error"),
    ("aurc", "F14_selective_risk", "Area under risk-coverage curve"),
]:
    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=common_cal,
        x="model", y=metric,
        hue="method",
        hue_order=METHODS,
        palette=COLORS,
        errorbar=None,
        ax=ax,
    )

    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.legend(title=None)
    save_fig(fig, name)

models = sorted(valid.model.unique())

fig, axes = plt.subplots(
    3, 4, figsize=(12, 9),
    sharex=True, sharey=True,
)

for ax, model in zip(axes.flat, models):
    ax.plot([0, 1], [0, 1], "--", color="gray")

    for method in METHODS:
        g = reliability[
            (reliability.subset == "common_valid") &
            (reliability.model == model) &
            (reliability.method == method)
        ].sort_values("confidence")

        ax.plot(
            g.confidence, g.accuracy,
            marker="o", markersize=3,
            color=COLORS[method],
            label=method,
        )

    ax.set_title(model, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

for ax in list(axes.flat)[len(models):]:
    ax.axis("off")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2)
fig.supxlabel("Mean predicted confidence")
fig.supylabel("Observed accuracy")
fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
save_fig(fig, "F15_reliability_diagrams")

fig, axes = plt.subplots(
    3, 4, figsize=(12, 9),
    sharex=True, sharey=True,
)

for ax, model in zip(axes.flat, models):
    for method in METHODS:
        g = risk_curves[
            (risk_curves.subset == "individual_valid") &
            (risk_curves.model == model) &
            (risk_curves.method == method)
        ].sort_values("scheduled_coverage")

        ax.plot(
            g.scheduled_coverage,
            g.risk,
            color=COLORS[method],
            label=method,
        )

    ax.set_title(model, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

for ax in list(axes.flat)[len(models):]:
    ax.axis("off")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2)
fig.supxlabel("Coverage of all scheduled tasks")
fig.supylabel("Error rate among retained decisions")
fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
save_fig(fig, "F16_risk_coverage_curves")

# ---------------------------------------------------
# Reproducibility metadata
# ---------------------------------------------------

manifest = {
    "scope": args.scope,
    "input_sha256": sha(SOURCE),
    "script_sha256": sha(Path(__file__)),
    "scheduled_probability_records": len(records),
    "valid_probability_records": len(valid),
    "exact_reference_tasks": len(target_ids),
    "calibration_bins": BINS,
    "probability_sum_tolerance": TOL,
    "log_probability_floor": EPS,
    "brier_definition": "sum of squared class errors",
    "js_log_base": 2,
    "cross_entropy_log_base": "natural",
    "bootstrap_iterations": 10000,
    "bootstrap_seed": 20261221,
    "fidelity_bootstrap_unit": "individual task",
    "comparison_subsets": [
        "individual_valid",
        "common_valid",
    ],
    "aurc_definition": "tie-aware conditional coverage",
    "created_utc": datetime.now(timezone.utc).isoformat(),
}

(OUT / "probability_analysis_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n===== PROBABILITY VALIDATION REASONS =====")
print(reasons.to_string(index=False))

print("\n===== COMMON-SUBSET CALIBRATION =====")
print(common_cal.to_string(index=False))

print("\nPROBABILITY ANALYSIS PASS")
print("OUTPUT:", OUT)
