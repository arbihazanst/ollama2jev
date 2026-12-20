#!/usr/bin/env python3
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(
    ROOT / "experiments/02_zero_shot_ablation/scripts"
))

import run_z0_zero_shot as z0
import run_ollama2jev_jevbench as z1

from ollama import Client
from llm2jev import OllamaBackend, LLM2Jev, JevRequest

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not HOST.startswith(("http://", "https://")):
    HOST = "http://" + HOST

DATASET = Path(os.environ.get(
    "JEVBENCH_DATASET",
    str(z0.DEFAULT_DATASET_DIR)
))

SMOKE = "--smoke" in sys.argv
OUT = BASE / "results" / ("smoke_overnight" if SMOKE else "overnight")
OUT.mkdir(parents=True, exist_ok=True)

MODELS = z0.MODELS
TASKS = z0.load_tasks(DATASET, SMOKE)
CLIENT = Client(host=HOST, timeout=300)
METHODS = ["Z5", "Z0", "Z1"]

def api_get(path):
    with urllib.request.urlopen(HOST + path, timeout=30) as r:
        return json.load(r)

def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()

def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)

def command(*args):
    return subprocess.check_output(
        args, text=True, cwd=ROOT
    ).strip()

def environment():
    tags = {
        m["name"]: m["digest"]
        for m in api_get("/api/tags")["models"]
    }
    missing = [m for m in MODELS if m not in tags]
    if missing:
        raise RuntimeError(f"Missing model tags: {missing}")

    return {
        "git_commit": command("git", "rev-parse", "HEAD"),
        "ollama_version": api_get("/api/version"),
        "model_digests": {m: tags[m] for m in MODELS},
        "dataset_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATASET.glob("*.jsonl"))
        },
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "models": MODELS,
        "task_count": len(TASKS),
        "methods": METHODS,
        "host": HOST,
        "temperature": 0,
        "seed_z0_z5": 0,
        "top_logprobs": 20,
        "smoke": SMOKE
    }

def make_record(task, model, method):
    return {
        "id": task["id"],
        "family": task.get("family"),
        "question_type": task["question"]["type"],
        "model": model,
        "method": method,
        "expected": str(task["expected"]),
        "correct": False,
        "status": "error"
    }

def run_z5(task, model):
    record = make_record(task, model, "Z5")
    labels = z0.label_set(task)

    if len(labels) > 26:
        raise ValueError("More than 26 options")

    mapping = {
        chr(65 + i): str(label)
        for i, label in enumerate(labels)
    }

    spec = task["question"]
    criteria = spec.get("criteria")
    kind = spec["type"]

    descriptions = []
    for code, label in mapping.items():
        if kind == "choice":
            desc = criteria[label]
        elif kind == "score":
            desc = criteria[int(label)]
        else:
            key = "true" if label == "yes" else "false"
            desc = (criteria or {}).get(
                key, "The proposition is " + key
            )
        descriptions.append(
            f"{code}: {label} — {z0.as_text(desc)}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Solve the structured decision task. "
                "Output exactly one allowed capital letter. "
                "Do not explain your answer."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question type: {kind}\n\n"
                f"Instructions:\n"
                f"{z0.as_text(spec.get('instructions'))}\n\n"
                f"State / evidence:\n"
                f"{z0.as_text(task['state'])}\n\n"
                "Allowed options:\n"
                + "\n".join(descriptions)
                + "\n\nRespond with exactly one option letter."
            )
        }
    ]

    record.update({
        "mapping": mapping,
        "messages": messages,
        "prompt_sha256": sha256(dump(messages)),
        "prompt_version": "z5-option-label-v1"
    })

    start = time.perf_counter()

    try:
        response = CLIENT.chat(
            model=model,
            messages=messages,
            stream=False,
            think=False,
            logprobs=True,
            top_logprobs=20,
            keep_alive="10m",
            options={
                "temperature": 0,
                "seed": 0,
                "num_predict": 1
            }
        )
        record["latency_s"] = time.perf_counter() - start

        raw = response.model_dump(mode="json")
        record["raw_response"] = raw

        positions = raw.get("logprobs") or []
        top = (
            positions[0].get("top_logprobs") or []
            if positions else []
        )

        record["top_logprobs"] = top
        record["generated_text"] = (
            raw.get("message", {}).get("content")
        )

        # Strict primary verbalizer: exact capital letter.
        # Do not silently merge case or whitespace variants.
        scores = {}

        for item in top:
            token = item.get("token")
            lp = item.get("logprob")
            if token in mapping and isinstance(lp, (int, float)):
                if math.isfinite(lp):
                    scores[token] = float(lp)

        missing = [code for code in mapping if code not in scores]
        record["missing_labels"] = missing
        record["label_logprobs"] = scores

        if missing:
            record["status"] = "incomplete"
            return record

        peak = max(scores.values())
        weights = {
            code: math.exp(lp - peak)
            for code, lp in scores.items()
        }
        total = sum(weights.values())

        probs = {
            mapping[code]: weights[code] / total
            for code in mapping
        }

        prediction = max(probs, key=probs.get)

        record.update({
            "status": "ok",
            "probabilities": probs,
            "prediction": prediction,
            "correct": prediction == record["expected"],
            "confidence": probs[prediction],
            "input_tokens": raw.get("prompt_eval_count"),
            "output_tokens": raw.get("eval_count")
        })

    except Exception as exc:
        record.update({
            "latency_s": time.perf_counter() - start,
            "error": f"{type(exc).__name__}: {exc}"
        })

    return record

def run_z1(task, model, backend):
    record = make_record(task, model, "Z1")
    start = time.perf_counter()

    try:
        kind = task["question"]["type"]
        question = z1.make_question(task["question"])

        request = JevRequest(
            model=model,
            state=task["state"],
            questions={"decision": question}
        )

        response = LLM2Jev(
            backend=backend
        ).evaluate(request)

        answer = response.answers["decision"]
        prediction = str(z1.extract_prediction(answer, kind))

        if kind == "noul":
            p = float(answer.noul)
            probs = {"yes": p, "no": 1 - p}
        else:
            probs = {
                str(k): float(v)
                for k, v in answer.probabilities.items()
            }

        expected_labels = set(map(str, z0.label_set(task)))
        valid = (
            set(probs) == expected_labels
            and all(math.isfinite(p) and p >= 0
                    for p in probs.values())
            and abs(sum(probs.values()) - 1) < 1e-5
        )

        record.update({
            "status": "ok" if valid else "incomplete",
            "prediction": prediction,
            "probabilities": probs,
            "correct": valid and prediction == record["expected"],
            "diagnostics": backend.get_diagnostics(),
            "diagnostic_summary": backend.diagnostic_summary(),
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens
        })

    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["latency_s"] = time.perf_counter() - start
    return record

def existing(path):
    if not path.exists():
        return {}
    return {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        )
    }

def summary(rows):
    n = len(TASKS)
    complete = [r for r in rows if r["status"] == "ok"]
    latencies = [
        r["latency_s"] for r in rows
        if isinstance(r.get("latency_s"), (int, float))
    ]
    return {
        "scheduled": n,
        "recorded": len(rows),
        "complete": len(complete),
        "coverage": len(complete) / n,
        "correct": sum(bool(r["correct"]) for r in rows),
        "strict_accuracy": sum(
            bool(r["correct"]) for r in rows
        ) / n,
        "status_counts": dict(Counter(
            r["status"] for r in rows
        )),
        "median_latency_s": (
            statistics.median(latencies)
            if latencies else None
        )
    }

def main():
    env = environment()
    manifest = OUT / "environment.json"

    if manifest.exists():
        if json.loads(manifest.read_text()) != env:
            raise RuntimeError(
                "Environment changed. Use a new result directory."
            )
    else:
        manifest.write_text(dump(env) + "\n")

    summaries = {}

    print(
        f"START: {len(MODELS)} models, "
        f"{len(TASKS)} tasks, methods={METHODS}",
        flush=True
    )

    for method in METHODS:
        for model in MODELS:
            name = z0.safe_model_name(model)
            path = OUT / f"{method}_{name}.jsonl"
            previous = existing(path)

            print(
                f"\n=== {method} | {model} | "
                f"resume={len(previous)} ===",
                flush=True
            )

            current_digest = {
                m["name"]: m["digest"]
                for m in api_get("/api/tags")["models"]
            }.get(model)

            if current_digest != env["model_digests"][model]:
                raise RuntimeError(f"Digest changed: {model}")

            backend = (
                OllamaBackend(
                    host=HOST,
                    top_logprobs=20,
                    temperature=0.0,
                    think=False,
                    keep_alive="10m"
                )
                if method == "Z1" else None
            )

            with path.open("a", buffering=1) as f:
                for i, task in enumerate(TASKS, 1):
                    if task["id"] in previous:
                        continue

                    if method == "Z5":
                        row = run_z5(task, model)
                    elif method == "Z0":
                        row = z0.infer_one(
                            CLIENT, task, model,
                            {
                                "temperature": 0.0,
                                "seed": 0,
                                "num_predict": 64
                            },
                            "10m"
                        )
                        row["method"] = "Z0"
                    else:
                        row = run_z1(task, model, backend)

                    f.write(dump(row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    previous[task["id"]] = row

                    print(
                        f"[{method}] [{model}] "
                        f"{i}/{len(TASKS)} "
                        f"{task['id']} "
                        f"{row['status']} "
                        f"correct={row['correct']} "
                        f"{row.get('latency_s', 0):.2f}s",
                        flush=True
                    )

            result = summary(list(previous.values()))
            summaries[f"{method}/{model}"] = result

            tmp = OUT / "summary.tmp"
            tmp.write_text(dump(summaries) + "\n")
            tmp.replace(OUT / "summary.json")

            print("SUMMARY:", dump(result), flush=True)

    print("ALL EXPERIMENTS COMPLETED", flush=True)

if __name__ == "__main__":
    main()
