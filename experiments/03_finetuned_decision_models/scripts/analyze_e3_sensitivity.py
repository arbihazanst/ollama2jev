#!/usr/bin/env python3

import csv
import json
import itertools
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "consolidated"
DATA = Path.home() / "Research/jevbench/datasets/public"

SEED = 20261220
N_BOOT = 20000
ALPHA = 0.05

rng = np.random.default_rng(SEED)


def save_json(name, data):
    path = OUT / name
    path.write_text(json.dumps(data, indent=2) + "\n")
    print("Saved:", path)


def save_csv(name, rows):
    path = OUT / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)


# 1. Read authoritative dataset grouping

tasks = {}
clusters = defaultdict(list)

for tier in ("easy", "original", "hard"):
    path = DATA / f"{tier}.jsonl"

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    for r in rows:
        tid = r["id"]
        assert tid not in tasks

        group = r.get("group")

        cluster = (
            tier,
            "group:" + str(group)
            if group is not None
            else "singleton:" + tid
        )

        tasks[tid] = {
            "tier": tier,
            "group": group,
            "cluster": cluster,
            "primitive": r["question"]["type"],
            "family": r["family"],
        }

        clusters[cluster].append(tid)

assert len(tasks) == 231

print("\n=== DATASET CLUSTER AUDIT ===")

cluster_audit = {}

for tier in ("easy", "original", "hard"):
    groups = [
        ids for key, ids in clusters.items()
        if key[0] == tier
    ]

    sizes = Counter(map(len, groups))

    cluster_audit[tier] = {
        "tasks": sum(map(len, groups)),
        "clusters": len(groups),
        "cluster_size_distribution": dict(sizes),
    }

    print(tier, cluster_audit[tier])

cluster_audit["total_clusters"] = len(clusters)

print("Total clusters:", len(clusters))

save_json("cluster_structure_audit.json", cluster_audit)

save_csv("task_cluster_mapping.csv", [
    {
        "task_id": tid,
        "tier": r["tier"],
        "family": r["family"],
        "primitive": r["primitive"],
        "cluster": "::".join(r["cluster"]),
    }
    for tid, r in sorted(tasks.items())
])


# 2. Read consolidated experimental results

with (OUT / "task_level_results.csv").open() as f:
    rows = list(csv.DictReader(f))

models = sorted({r["model"] for r in rows})
task_ids = sorted(tasks)

assert len(models) == 20
assert len(rows) == 4620

records = {}

for r in rows:
    key = (r["model"], r["task_id"])
    assert key not in records
    assert r["task_id"] in tasks
    assert r["primitive"] == tasks[r["task_id"]]["primitive"]

    records[key] = int(
        r["status"] == "ok"
        and r["correct"] in ("1", "True", "true")
    )

matrix = np.array([
    [records[(model, tid)] for model in models]
    for tid in task_ids
], dtype=np.int64)

assert matrix.shape == (231, 20)

index = {
    tid: i for i, tid in enumerate(task_ids)
}


# 3. Difficulty-specific accuracy

difficulty_results = []

print("\n=== DIFFICULTY-SPECIFIC ACCURACY ===")

for j, model in enumerate(models):
    result = {"model": model}

    for tier in ("easy", "original", "hard"):
        ids = [
            index[tid] for tid in task_ids
            if tasks[tid]["tier"] == tier
        ]

        correct = int(matrix[ids, j].sum())

        result[f"{tier}_tasks"] = len(ids)
        result[f"{tier}_correct"] = correct
        result[f"{tier}_accuracy"] = correct / len(ids)

    difficulty_results.append(result)

    print(
        f"{model:38s} "
        f"easy={result['easy_accuracy']*100:6.2f}% "
        f"original={result['original_accuracy']*100:6.2f}% "
        f"hard={result['hard_accuracy']*100:6.2f}%"
    )

save_csv("difficulty_results.csv", difficulty_results)


# 4. Stratified cluster bootstrap

def cluster_bootstrap(ids):

    selected = set(ids)

    estimates = np.zeros(
        (N_BOOT, len(models)), dtype=float
    )

    for tier in ("easy", "original", "hard"):

        groups = [
            [index[t] for t in members if t in selected]
            for key, members in clusters.items()
            if key[0] == tier
        ]

        groups = [g for g in groups if g]

        if not groups:
            continue

        sums = np.array([
            matrix[g].sum(axis=0) for g in groups
        ])

        sizes = np.array([len(g) for g in groups])

        draws = rng.integers(
            0, len(groups),
            size=(N_BOOT, len(groups))
        )

        numerator = sums[draws].sum(axis=1)
        denominator = sizes[draws].sum(axis=1)

        # Preserve original difficulty-tier weights.
        weight = sizes.sum() / len(ids)

        estimates += (
            numerator / denominator[:, None]
        ) * weight

    return estimates


# 5. Exact cluster-level sign-flip test
# Dynamic programming over integer cluster differences.

def cluster_signflip(a, b, ids):

    selected = set(ids)
    differences = []

    for members in clusters.values():

        positions = [
            index[t] for t in members
            if t in selected
        ]

        if not positions:
            continue

        delta = int(
            matrix[positions, b].sum()
            - matrix[positions, a].sum()
        )

        if delta:
            differences.append(delta)

    observed = abs(sum(differences))

    distribution = {0: 1}

    for delta in differences:
        updated = defaultdict(int)

        for value, count in distribution.items():
            updated[value + delta] += count
            updated[value - delta] += count

        distribution = dict(updated)

    extreme = sum(
        count for value, count in distribution.items()
        if abs(value) >= observed
    )

    return (
        extreme / (2 ** len(differences)),
        len(differences)
    )


def holm(rows):
    order = sorted(
        range(len(rows)),
        key=lambda i: rows[i]["p_cluster_raw"]
    )

    previous = 0.0

    for rank, i in enumerate(order):
        adjusted = min(
            1.0,
            max(
                previous,
                (len(rows)-rank)
                * rows[i]["p_cluster_raw"]
            )
        )

        rows[i]["p_cluster_holm"] = adjusted
        rows[i]["cluster_significant"] = adjusted < ALPHA
        previous = adjusted


# 6. Analyze both evaluation populations

overview = {}

populations = {
    "primary": task_ids,
    "matched_choice_noul": [
        tid for tid in task_ids
        if tasks[tid]["primitive"] in ("choice", "noul")
    ],
}

assert len(populations["matched_choice_noul"]) == 213

for population, ids in populations.items():

    print("\n=== SENSITIVITY:", population, "===")

    boot = cluster_bootstrap(ids)

    observed = matrix[
        [index[t] for t in ids]
    ].mean(axis=0)

    model_results = []

    for j, model in enumerate(models):

        low, high = np.quantile(
            boot[:, j], [0.025, 0.975]
        )

        model_results.append({
            "model": model,
            "tasks": len(ids),
            "accuracy": float(observed[j]),
            "cluster_ci_low": float(low),
            "cluster_ci_high": float(high),
        })

    model_results.sort(
        key=lambda r: -r["accuracy"]
    )

    save_csv(
        f"cluster_bootstrap_{population}.csv",
        model_results
    )

    for r in model_results:
        print(
            f"{r['model']:38s} "
            f"{r['accuracy']*100:6.2f}% "
            f"CI=[{r['cluster_ci_low']*100:.2f}, "
            f"{r['cluster_ci_high']*100:.2f}]"
        )

    # Load existing task-level McNemar comparisons.

    with (
        OUT / f"pairwise_mcnemar_{population}.csv"
    ).open() as f:
        old = {
            (r["model_a"], r["model_b"]): r
            for r in csv.DictReader(f)
        }

    pair_results = []

    for a, b in itertools.combinations(
        range(len(models)), 2
    ):

        p, informative = cluster_signflip(a, b, ids)

        delta = boot[:, b] - boot[:, a]

        low, high = np.quantile(
            delta, [0.025, 0.975]
        )

        previous = old[(models[a], models[b])]

        pair_results.append({
            "model_a": models[a],
            "model_b": models[b],
            "difference_b_minus_a_pp": float(
                (observed[b]-observed[a])*100
            ),
            "cluster_ci_low_pp": float(low*100),
            "cluster_ci_high_pp": float(high*100),
            "informative_clusters": informative,
            "p_cluster_raw": p,
            "p_task_holm": float(previous["p_holm"]),
            "task_significant": (
                float(previous["p_holm"]) < ALPHA
            ),
        })

    holm(pair_results)

    for r in pair_results:
        r["significance_changed"] = (
            r["cluster_significant"]
            != r["task_significant"]
        )

    save_csv(
        f"cluster_pairwise_{population}.csv",
        pair_results
    )

    changes = [
        r for r in pair_results
        if r["significance_changed"]
    ]

    leader = model_results[0]["model"]

    leader_pairs = [
        r for r in pair_results
        if leader in (r["model_a"], r["model_b"])
    ]

    result = {
        "tasks": len(ids),
        "clusters": len({
            tasks[t]["cluster"] for t in ids
        }),
        "bootstrap_replicates": N_BOOT,
        "task_significant_pairs": sum(
            r["task_significant"] for r in pair_results
        ),
        "cluster_significant_pairs": sum(
            r["cluster_significant"] for r in pair_results
        ),
        "unchanged_significance": len(pair_results)-len(changes),
        "changed_significance": len(changes),
        "leader": leader,
        "leader_significant_comparisons": sum(
            r["cluster_significant"] for r in leader_pairs
        ),
        "changed_pairs": changes,
        "leader_comparisons": leader_pairs,
    }

    overview[population] = result

    print("\nTask-level significant pairs:",
          result["task_significant_pairs"])

    print("Cluster-level significant pairs:",
          result["cluster_significant_pairs"])

    print("Unchanged significance:",
          result["unchanged_significance"], "/190")

    print("Changed significance:",
          result["changed_significance"], "/190")

    print("Leader significant comparisons:",
          result["leader_significant_comparisons"], "/19")

    print("\nCHANGED COMPARISONS:")

    for r in changes:
        print(
            r["model_a"], "vs", r["model_b"],
            "task_p=", r["p_task_holm"],
            "cluster_p=", r["p_cluster_holm"]
        )

save_json("cluster_sensitivity_overview.json", {
    "seed": SEED,
    "cluster_audit": cluster_audit,
    "populations": overview,
})

print("\nALL CLUSTER SENSITIVITY ANALYSES FINISHED")
