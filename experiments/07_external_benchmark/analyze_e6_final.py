from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(__file__).resolve().parent
OUT = BASE / "analysis/full2352"

DIAG = OUT / "diagnostics"
TABLES = OUT / "tables"
STATS = OUT / "statistics"
FIGURES = OUT / "figures"

DATASET = (
    Path.home()
    / "opendecisions_external/opendecisions.jsonl"
)

SEED = 20261221
BOOTSTRAPS = 10000
PERMUTATIONS = 100000

EXPECTED_DATASET_SHA = (
    "78614972006c5e5efbbfc121ce31e15cf"
    "576ef6c0cdf24a229b33d34d2bfcda6"
)

METRICS = [
    "js_divergence_bits",
    "total_variation",
    "soft_squared_error",
    "cross_entropy_nats",
    "kl_target_prediction_nats",
]

for directory in [DIAG, TABLES, STATS, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(df, directory, name):
    path = directory / name
    df.to_csv(path, index=False)
    print("SAVED:", path.name)


def save_figure(fig, name):
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
    print("FIGURE:", name)


# ============================================================
# INPUT VALIDATION
# ============================================================

print("===== FINAL E6 ANALYSIS =====")

assert sha256(DATASET) == EXPECTED_DATASET_SHA

decisions = pd.read_csv(
    DIAG / "validated_decisions.csv",
    dtype={"id": str, "cluster": str},
)

fidelity = pd.read_csv(
    DIAG / "A7_task_probability_fidelity.csv"
)

validation = pd.read_csv(
    DIAG / "A7_probability_validation.csv"
)

incomplete = pd.read_csv(
    DIAG / "z5_incomplete_details.csv",
    keep_default_na=False,
)

risk = pd.read_csv(
    TABLES / "A8_risk_coverage.csv"
)

assert len(decisions) == 77616
assert decisions["id"].nunique() == 2352
assert decisions["model"].nunique() == 11

assert not decisions.duplicated(
    ["id", "model", "method"]
).any()

assert len(validation) == 51744
assert len(incomplete) == 912

assert set(decisions["method"]) == {
    "Z0", "Z1", "Z5"
}

assert decisions["correct"].isin([0, 1]).all()
assert decisions["valid"].isin([0, 1]).all()

assert (
    decisions["correct"] <= decisions["valid"]
).all()

cluster_map = decisions[
    ["id", "cluster"]
].drop_duplicates()

assert len(cluster_map) == 2352
assert cluster_map["cluster"].notna().all()

models = sorted(decisions["model"].unique())

print("INPUT VALIDATION PASS")
print("TASKS:", decisions["id"].nunique())
print("CLUSTERS:", cluster_map["cluster"].nunique())
print("MODELS:", len(models))


# ============================================================
# REFERENCE ZERO-COMPLETION AUDIT
# ============================================================

print("\n===== REFERENCE AUDIT =====")

affected = []
reference_ids = set()

with DATASET.open(
    encoding="utf-8",
    newline="\n",
) as f:
    for line in f:
        if not line.strip():
            continue

        task = json.loads(line)
        target = task.get("target_probs")

        if target is None:
            continue

        reference_ids.add(task["id"])

        labels = set(map(str, task["labels"]))
        observed = set(target)

        assert all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v >= 0
            for v in target.values()
        )

        assert math.isclose(
            sum(target.values()),
            1.0,
            rel_tol=0,
            abs_tol=1e-12,
        )

        if labels == observed:
            continue

        assert labels == {"0", "1", "2", "3"}
        assert labels - observed == {"3"}
        assert not observed - labels
        assert task["question"]["type"] == "score"

        completed = dict(target)
        completed["3"] = 0.0

        affected.append({
            "id": task["id"],
            "labels": task["labels"],
            "original_target_probs": target,
            "completed_target_probs": completed,
            "missing_labels": ["3"],
        })

excluded_ids = {r["id"] for r in affected}

assert len(reference_ids) == 129
assert len(excluded_ids) == 6

audit = {
    "protocol": "e6-reference-zero-completion-v1",
    "dataset_sha256": sha256(DATASET),
    "reference_tasks": 129,
    "zero_completed_tasks": 6,
    "originally_complete_tasks": 123,
    "affected_scheduled_records": 132,
    "assumption": (
        "Omitted declared labels have zero mass "
        "when supplied reference probabilities "
        "already sum to unity."
    ),
    "original_dataset_modified": False,
    "original_inference_records_modified": False,
    "predicted_distributions_modified": False,
    "affected_tasks": affected,
}

audit_path = (
    DIAG / "A7_reference_zero_completion_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8",
)

print("REFERENCE AUDIT PASS")
print("REFERENCE TASKS:", len(reference_ids))
print("ZERO-COMPLETED:", len(excluded_ids))


# ============================================================
# CLUSTER BOOTSTRAP AND SIGN-FLIP TEST
# ============================================================

def cluster_statistics(frame, value_col, seed=SEED):
    """
    Task-weighted mean difference.

    Bootstrap resamples complete clusters.
    Sign-flip test flips paired differences jointly
    within each cluster.
    """

    assert len(frame) > 0
    assert frame[value_col].notna().all()

    grouped = (
        frame.groupby("cluster", sort=True)[value_col]
        .agg(["sum", "size"])
    )

    sums = grouped["sum"].to_numpy(float)
    sizes = grouped["size"].to_numpy(float)

    k = len(grouped)
    observed = sums.sum() / sizes.sum()

    rng = np.random.default_rng(seed)

    boot = []

    for start in range(0, BOOTSTRAPS, 250):
        b = min(250, BOOTSTRAPS - start)

        idx = rng.integers(
            0, k, size=(b, k)
        )

        estimates = (
            sums[idx].sum(axis=1)
            / sizes[idx].sum(axis=1)
        )

        boot.extend(estimates)

    low, high = np.quantile(
        boot, [0.025, 0.975]
    )

    # Zero-sum clusters do not affect the
    # sign-flip null distribution.
    nonzero = sums[sums != 0]

    extreme = 0

    if len(nonzero) == 0:
        p = 1.0
    else:
        observed_sum = abs(sums.sum())

        for start in range(
            0, PERMUTATIONS, 250
        ):
            b = min(
                250, PERMUTATIONS - start
            )

            signs = (
                rng.integers(
                    0, 2,
                    size=(b, len(nonzero)),
                    dtype=np.int8,
                ) * 2 - 1
            )

            simulated = signs @ nonzero

            extreme += np.count_nonzero(
                np.abs(simulated)
                >= observed_sum - 1e-12
            )

        p = (
            (extreme + 1)
            / (PERMUTATIONS + 1)
        )

    return {
        "n": len(frame),
        "clusters": k,
        "delta": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_cluster_signflip": float(p),
    }


# ============================================================
# A7-S / A7-C:
# REFERENCE SENSITIVITY AND CLUSTER-AWARE FIDELITY
# ============================================================

print("\n===== A7 REFERENCE SENSITIVITY =====")

assert not fidelity.duplicated(
    ["id", "model", "method"]
).any()

assert set(fidelity["id"]) <= reference_ids

fidelity = fidelity.merge(
    cluster_map,
    on="id",
    validate="many_to_one",
)

fidelity_rows = []

for subset, ids in [
    ("reference129", reference_ids),
    (
        "complete_reference123",
        reference_ids - excluded_ids,
    ),
]:
    for model in models:
        data = fidelity[
            (fidelity["model"] == model)
            & fidelity["id"].isin(ids)
        ]

        for metric in METRICS:
            wide = data.pivot(
                index=["id", "cluster"],
                columns="method",
                values=metric,
            )

            wide = (
                wide[["Z1", "Z5"]]
                .dropna()
                .reset_index()
            )

            wide["difference"] = (
                wide["Z5"] - wide["Z1"]
            )

            result = cluster_statistics(
                wide,
                "difference",
            )

            fidelity_rows.append({
                "subset": subset,
                "model": model,
                "metric": metric,
                "scheduled_tasks": len(ids),
                "common_valid_coverage":
                    len(wide) / len(ids),
                "Z1_mean": wide["Z1"].mean(),
                "Z5_mean": wide["Z5"].mean(),
                **result,
            })

fidelity_results = pd.DataFrame(
    fidelity_rows
)

# Exploratory multiplicity adjustment:
# one family per reference subset.
for subset, group in fidelity_results.groupby(
    "subset"
):
    fidelity_results.loc[
        group.index, "p_holm"
    ] = multipletests(
        group["p_cluster_signflip"],
        method="holm",
    )[1]

save_csv(
    fidelity_results,
    STATS,
    "A7_cluster_reference_sensitivity.csv",
)

comparison = fidelity_results.pivot(
    index=["model", "metric"],
    columns="subset",
    values="delta",
).reset_index()

comparison["direction_preserved"] = (
    np.sign(comparison["reference129"])
    == np.sign(
        comparison["complete_reference123"]
    )
)

save_csv(
    comparison,
    TABLES,
    "A7_reference_sensitivity_comparison.csv",
)

print(
    "REFERENCE SENSITIVITY DIRECTIONS:",
    int(comparison["direction_preserved"].sum()),
    "/",
    len(comparison),
)

print(
    comparison[
        comparison["metric"]
        == "js_divergence_bits"
    ].to_string(index=False)
)


# ============================================================
# A13 / A14:
# STRICT AND COMMON-VALID PAIRED ACCURACY
# ============================================================

print("\n===== A13 / A14 PAIRED ACCURACY =====")

paired_rows = []
decomposition_rows = []

for model in models:
    data = decisions[
        decisions["model"] == model
    ]

    wide = data.pivot(
        index=["id", "cluster"],
        columns="method",
        values=["correct", "valid"],
    )

    assert len(wide) == 2352

    for baseline in ["Z0", "Z1"]:
        pair = pd.DataFrame({
            "proposed_correct":
                wide[("correct", "Z5")],
            "baseline_correct":
                wide[("correct", baseline)],
            "proposed_valid":
                wide[("valid", "Z5")],
            "baseline_valid":
                wide[("valid", baseline)],
        }).reset_index()

        pair["difference"] = (
            pair["proposed_correct"]
            - pair["baseline_correct"]
        )

        both = (
            (pair["proposed_valid"] == 1)
            & (pair["baseline_valid"] == 1)
        )

        proposed_only = (
            (pair["proposed_valid"] == 1)
            & (pair["baseline_valid"] == 0)
        )

        baseline_only = (
            (pair["proposed_valid"] == 0)
            & (pair["baseline_valid"] == 1)
        )

        neither = (
            (pair["proposed_valid"] == 0)
            & (pair["baseline_valid"] == 0)
        )

        n = len(pair)

        common_component = (
            pair.loc[both, "difference"].sum()
            / n
        )

        proposed_component = (
            pair.loc[
                proposed_only,
                "proposed_correct",
            ].sum() / n
        )

        baseline_component = (
            -pair.loc[
                baseline_only,
                "baseline_correct",
            ].sum() / n
        )

        strict_delta = pair["difference"].mean()

        assert np.isclose(
            strict_delta,
            common_component
            + proposed_component
            + baseline_component,
        )

        decomposition_rows.append({
            "model": model,
            "baseline": baseline,
            "scheduled_tasks": n,
            "both_valid": int(both.sum()),
            "Z5_only_valid":
                int(proposed_only.sum()),
            "baseline_only_valid":
                int(baseline_only.sum()),
            "neither_valid":
                int(neither.sum()),
            "strict_delta": strict_delta,
            "common_valid_contribution":
                common_component,
            "Z5_only_contribution":
                proposed_component,
            "baseline_only_contribution":
                baseline_component,
        })

        for subset, selected in [
            ("strict", pair),
            ("common_valid", pair.loc[both]),
        ]:
            recovered = int(
                (selected["difference"] == 1).sum()
            )

            regressed = int(
                (selected["difference"] == -1).sum()
            )

            discordant = recovered + regressed

            p_mcnemar = (
                binomtest(
                    recovered,
                    discordant,
                    0.5,
                ).pvalue
                if discordant else 1.0
            )

            result = cluster_statistics(
                selected,
                "difference",
            )

            paired_rows.append({
                "model": model,
                "baseline": baseline,
                "subset": subset,
                "scheduled_tasks": n,
                "subset_coverage":
                    len(selected) / n,
                "Z5_accuracy":
                    selected[
                        "proposed_correct"
                    ].mean(),
                "baseline_accuracy":
                    selected[
                        "baseline_correct"
                    ].mean(),
                "recovered": recovered,
                "regressed": regressed,
                "p_mcnemar": p_mcnemar,
                **result,
            })

paired = pd.DataFrame(paired_rows)

# Separate primary strict and secondary
# common-valid families, 22 tests each.
for subset, group in paired.groupby("subset"):
    assert len(group) == 22

    paired.loc[
        group.index, "p_cluster_holm"
    ] = multipletests(
        group["p_cluster_signflip"],
        method="holm",
    )[1]

    paired.loc[
        group.index, "p_mcnemar_holm"
    ] = multipletests(
        group["p_mcnemar"],
        method="holm",
    )[1]

paired["significant_cluster_holm"] = (
    paired["p_cluster_holm"] < 0.05
)

decomposition = pd.DataFrame(
    decomposition_rows
)

save_csv(
    paired,
    STATS,
    "A13_A14_cluster_paired_accuracy.csv",
)

save_csv(
    decomposition,
    TABLES,
    "A14_strict_accuracy_decomposition.csv",
)

print(
    paired[
        [
            "model",
            "baseline",
            "subset",
            "n",
            "delta",
            "ci_low",
            "ci_high",
            "p_cluster_holm",
        ]
    ].to_string(index=False)
)

print("\nSIGNIFICANT COMPARISONS")

for subset, group in paired.groupby("subset"):
    sig = group[
        group["significant_cluster_holm"]
    ]

    print(
        subset,
        "positive:", int((sig["delta"] > 0).sum()),
        "negative:", int((sig["delta"] < 0).sum()),
    )


# ============================================================
# A15:
# DESCRIPTIVE EXTRACTION FAILURE ATTRIBUTION
# ============================================================

print("\n===== A15 EXTRACTION FAILURES =====")

failure_rows = []

for row in incomplete.itertuples(index=False):
    missing = json.loads(row.missing_labels)
    top = json.loads(row.top_logprobs)

    generated = str(row.generated_text)

    expected_letters = {
        chr(65 + i)
        for i in range(int(row.option_count))
    }

    assert set(missing) <= expected_letters

    raw_tokens = {
        str(item["token"])
        for item in top
    }

    stripped_tokens = {
        token.strip()
        for token in raw_tokens
    }

    missing_set = set(missing)

    whitespace_recoverable = (
        missing_set & stripped_tokens
    )

    lowercase_recoverable = (
        missing_set
        & {
            token.strip().upper()
            for token in raw_tokens
        }
    )

    failure_rows.append({
        "id": row.id,
        "model": row.model,
        "question_type": row.question_type,
        "option_count": row.option_count,
        "missing_label_count": len(missing),
        "all_labels_missing":
            missing_set == expected_letters,
        "generated_text": generated,
        "generated_exact_label":
            generated in expected_letters,
        "generated_stripped_label":
            generated.strip()
            in expected_letters,
        "returned_top_logprobs": len(top),
        "missing_labels_in_raw_top":
            len(missing_set & raw_tokens),
        "missing_labels_in_stripped_top":
            len(whitespace_recoverable),
        "missing_labels_in_casefolded_top":
            len(lowercase_recoverable),
        "all_missing_labels_absent_after_strip":
            bool(missing_set)
            and not whitespace_recoverable,
    })

failures = pd.DataFrame(failure_rows)

assert len(failures) == 912

failure_summary = (
    failures.groupby("model")
    .agg(
        failures=("id", "size"),
        mean_missing_labels=(
            "missing_label_count", "mean"
        ),
        all_labels_missing=(
            "all_labels_missing", "sum"
        ),
        generated_exact_label=(
            "generated_exact_label", "sum"
        ),
        generated_stripped_label=(
            "generated_stripped_label", "sum"
        ),
        all_missing_labels_absent_after_strip=(
            "all_missing_labels_absent_after_strip",
            "sum",
        ),
    )
    .reindex(models, fill_value=0)
    .reset_index()
)

failure_summary["scheduled_tasks"] = 2352

failure_summary["failure_rate"] = (
    failure_summary["failures"] / 2352
)

failure_summary["failure_share"] = (
    failure_summary["failures"] / 912
)

save_csv(
    failures,
    DIAG,
    "A15_extraction_failure_task_audit.csv",
)

save_csv(
    failure_summary,
    TABLES,
    "A15_extraction_failure_summary.csv",
)

z5 = decisions[
    decisions["method"] == "Z5"
].copy()

z5["failed"] = 1 - z5["valid"]

for field in [
    "question_type",
    "option_count",
    "tier",
    "family",
]:
    subgroup = (
        z5.groupby(["model", field])
        .agg(
            scheduled_tasks=("id", "size"),
            failures=("failed", "sum"),
        )
        .reset_index()
    )

    subgroup["failure_rate"] = (
        subgroup["failures"]
        / subgroup["scheduled_tasks"]
    )

    save_csv(
        subgroup,
        TABLES,
        f"A15_failure_by_{field}.csv",
    )

print(failure_summary.to_string(index=False))


# ============================================================
# A16:
# SCHEDULED-TASK SELECTIVE PREDICTION
# ============================================================

print("\n===== A16 SCHEDULED SELECTIVE RISK =====")

risk_rows = []

individual = risk[
    risk["subset"] == "individual_valid"
]

for (model, method), data in individual.groupby(
    ["model", "method"]
):
    max_coverage = data[
        "scheduled_coverage"
    ].max()

    for target in [0.25, 0.50, 0.75, 0.90, 0.95]:
        eligible = data[
            data["scheduled_coverage"]
            >= target - 1e-12
        ].sort_values("scheduled_coverage")

        if eligible.empty:
            achieved = np.nan
            observed_risk = np.nan
            threshold = np.nan
        else:
            selected = eligible.iloc[0]

            achieved = selected[
                "scheduled_coverage"
            ]

            observed_risk = selected["risk"]
            threshold = selected["threshold"]

        risk_rows.append({
            "model": model,
            "method": method,
            "target_scheduled_coverage": target,
            "maximum_scheduled_coverage":
                max_coverage,
            "target_reachable":
                not eligible.empty,
            "achieved_scheduled_coverage":
                achieved,
            "risk": observed_risk,
            "confidence_threshold": threshold,
        })

scheduled_risk = pd.DataFrame(risk_rows)

save_csv(
    scheduled_risk,
    TABLES,
    "A16_scheduled_coverage_risk.csv",
)

print(
    scheduled_risk[
        scheduled_risk[
            "target_scheduled_coverage"
        ] == 0.90
    ].to_string(index=False)
)


# ============================================================
# ADDITIONAL PUBLICATION FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# F17: Reference sensitivity

fig, ax = plt.subplots(figsize=(8, 6))

js = comparison[
    comparison["metric"] == "js_divergence_bits"
].set_index("model").reindex(models)

y = np.arange(len(models))

ax.scatter(
    js["reference129"],
    y - 0.10,
    label="129 references",
    marker="o",
)

ax.scatter(
    js["complete_reference123"],
    y + 0.10,
    label="123 complete references",
    marker="s",
)

for i, row in enumerate(js.itertuples()):
    ax.plot(
        [
            row.reference129,
            row.complete_reference123,
        ],
        [i - 0.10, i + 0.10],
        color="gray",
        alpha=0.4,
    )

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y, models)
ax.invert_yaxis()
ax.set_xlabel("JS divergence difference (Z5 - Z1)")
ax.legend()
ax.set_title("Reference preprocessing sensitivity")

save_figure(
    fig,
    "F17_reference_sensitivity",
)


# F18: Strict versus common-valid accuracy

fig, axes = plt.subplots(
    1, 2, figsize=(12, 6), sharey=True
)

for ax, baseline in zip(axes, ["Z0", "Z1"]):
    for subset, offset, marker in [
        ("strict", -0.13, "o"),
        ("common_valid", 0.13, "s"),
    ]:
        part = paired[
            (paired["baseline"] == baseline)
            & (paired["subset"] == subset)
        ].set_index("model").reindex(models)

        values = part["delta"].to_numpy() * 100

        low = part["ci_low"].to_numpy() * 100
        high = part["ci_high"].to_numpy() * 100

        ax.errorbar(
            values,
            y + offset,
            xerr=[
                np.maximum(0, values - low),
                np.maximum(0, high - values),
            ],
            fmt=marker,
            capsize=2,
            label=subset.replace("_", " "),
        )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Z5 versus {baseline}")
    ax.set_xlabel("Accuracy difference (pp)")
    ax.set_yticks(y, models)
    ax.legend()

axes[0].invert_yaxis()

save_figure(
    fig,
    "F18_strict_common_valid_forest",
)


# F19: Accuracy decomposition

fig, axes = plt.subplots(
    1, 2, figsize=(12, 6), sharey=True
)

for ax, baseline in zip(axes, ["Z0", "Z1"]):
    part = decomposition[
        decomposition["baseline"] == baseline
    ].set_index("model").reindex(models)

    for field, offset, label in [
        (
            "common_valid_contribution",
            -0.22,
            "Both valid",
        ),
        (
            "Z5_only_contribution",
            0,
            "Z5 only valid",
        ),
        (
            "baseline_only_contribution",
            0.22,
            "Baseline only valid",
        ),
    ]:
        ax.barh(
            y + offset,
            part[field] * 100,
            height=0.20,
            label=label,
        )

    ax.scatter(
        part["strict_delta"] * 100,
        y,
        marker="D",
        color="black",
        s=18,
        label="Net strict difference",
        zorder=4,
    )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, models)
    ax.set_title(f"Z5 versus {baseline}")
    ax.set_xlabel("Contribution (pp)")
    ax.legend(fontsize=8)

axes[0].invert_yaxis()

save_figure(
    fig,
    "F19_accuracy_failure_decomposition",
)


# F20: Failure rates by task type

subgroup = pd.read_csv(
    TABLES / "A15_failure_by_question_type.csv"
)

heat = subgroup.pivot(
    index="model",
    columns="question_type",
    values="failure_rate",
).reindex(models) * 100

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(
    heat.to_numpy(),
    aspect="auto",
    cmap="Oranges",
)

ax.set_xticks(
    np.arange(len(heat.columns)),
    heat.columns,
)

ax.set_yticks(y, models)

for i in range(len(models)):
    for j in range(len(heat.columns)):
        value = heat.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=9,
        )

fig.colorbar(
    image, ax=ax, label="Failure rate (%)"
)

ax.set_title("Z5 extraction failure by task type")

save_figure(
    fig,
    "F20_extraction_failure_heatmap",
)


# ============================================================
# FINAL MANIFEST
# ============================================================

manifest = {
    "protocol": "e6-final-analysis-v1",
    "dataset_sha256": sha256(DATASET),
    "script_sha256": sha256(Path(__file__)),
    "input_sha256": {
        str(path.relative_to(OUT)): sha256(path)
        for path in [
            DIAG / "validated_decisions.csv",
            DIAG / "A7_task_probability_fidelity.csv",
            DIAG / "A7_probability_validation.csv",
            DIAG / "z5_incomplete_details.csv",
            TABLES / "A8_risk_coverage.csv",
        ]
    },
    "tasks": 2352,
    "decision_records": 77616,
    "probability_records": 51744,
    "reference_tasks": 129,
    "reference_sensitivity_tasks": 123,
    "clusters": int(
        cluster_map["cluster"].nunique()
    ),
    "bootstrap_iterations": BOOTSTRAPS,
    "permutation_iterations": PERMUTATIONS,
    "seed": SEED,
    "bootstrap_unit": "task cluster",
    "test": "cluster-level paired sign-flip",
    "signflip_assumption": (
        "Independent clusters and joint "
        "sign symmetry under the null."
    ),
    "multiplicity": {
        "strict_accuracy": 22,
        "common_valid_accuracy": 22,
        "reference_fidelity_per_subset": 55,
    },
    "reference_fidelity_inference":
        "exploratory",
    "original_data_modified": False,
}

(OUT / "final_analysis_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)

print("\nFINAL E6 ANALYSIS PASS")
print("OUTPUT:", OUT)

