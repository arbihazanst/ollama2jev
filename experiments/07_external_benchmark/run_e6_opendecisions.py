#!/usr/bin/env python3
"""E6 OpenDecisions external validation; preserves E1B Z0/Z1/Z5 inference.
Default is read-only preflight. --run starts inference; --smoke uses a separate tiny subset.
Run against a clean separate worktree of experiment/e1b-tokenizer-validation.
"""
import argparse
import fcntl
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

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--dataset-dir", type=Path, default=Path.home() / "opendecisions_external")
parser.add_argument("--models-dir", type=Path, default=Path("/usr/share/ollama/.ollama/models"))
parser.add_argument("--host", default="http://127.0.0.1:11434")
parser.add_argument("--run", action="store_true")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
ROOT = args.repo.resolve()
DATASET = args.dataset_dir.resolve()
HOST = args.host.rstrip("/")
if not HOST.startswith(("http://", "https://")):
    HOST = "http://" + HOST
BASE = ROOT / "experiments/06_single_request_baseline"
OUT = DATASET / "results" / ("smoke" if args.smoke else "full")
SMOKE = args.smoke
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"),
                str(ROOT / "experiments/02_zero_shot_ablation/scripts"),
                str(BASE / "scripts")]
import run_z0_zero_shot as z0
import run_ollama2jev_jevbench as z1
import audit_e1b_tokenizers as audit
from ollama import Client
from llm2jev import OllamaBackend, LLM2Jev, JevRequest

MODELS = z0.MODELS
METHODS = ["Z5", "Z0", "Z1"]
CLIENT = Client(host=HOST, timeout=300)
TASKS = []
ALL_TASKS = []

def load_tasks():
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=DATASET, check=True)
    revision = (DATASET / "dataset_revision.txt").read_text().strip()
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid pinned dataset revision")
    tasks = [json.loads(line) for line in (DATASET / "opendecisions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    counts = Counter(t["question"]["type"] for t in tasks)
    if len(tasks) != 2352 or counts != {"choice":1178,"noul":586,"score":588}:
        raise ValueError(f"Unexpected dataset: {len(tasks)}, {counts}")
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate IDs")
    max_labels = 0
    probability_items = 0
    for t in tasks:
        labels = z0.label_set(t)
        expected = str(t["expected"])
        if len(labels) != len(set(labels)) or set(labels) != set(map(str,t["labels"])) or expected not in labels:
            raise ValueError(f"Label mismatch: {t['id']}")
        if not 2 <= len(labels) <= 7:
            raise ValueError(f"Unsupported option count: {t['id']}")
        max_labels = max(max_labels, len(labels))
        p = t.get("target_probs")
        if p:
            probability_items += 1
        # Validate every request using the real adapter schema without calling Ollama.
        try:
            q = z1.make_question(t["question"])
            JevRequest(model=MODELS[0], state=t["state"], questions={"decision":q})
            z0.make_messages(t)
        except Exception as e:
            raise ValueError(f"Adapter schema mismatch at {t['id']}: {e}") from e
    if probability_items != 129:
        raise ValueError(f"Expected 129 exact-probability items; got {probability_items}")
    print("DATASET:", len(tasks), dict(counts), "max labels:", max_labels,
          "target-probability items:", probability_items, "revision:", revision, flush=True)
    print("LABEL SOURCES:", dict(Counter(t["label_source"] for t in tasks)), flush=True)
    return tasks

def model_vocab(root, tag, expected):
    # Content-addressed archived manifest fallback for installations whose tag
    # manifest differs from the Ollama API digest (previously seen in E1B).
    tag_path = audit.manifest_for(root, tag)
    expected = expected.removeprefix("sha256:")
    candidates = [tag_path, root / "blobs" / ("sha256-" + expected)]
    for path in candidates:
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            break
    else:
        raise ValueError(f"No content-verified manifest for {tag}")
    manifest = json.loads(data)
    layers = [x for x in manifest["layers"] if x["mediaType"] == "application/vnd.ollama.image.model"]
    if len(layers) != 1:
        raise ValueError(f"Unexpected model layers: {tag}")
    layer = layers[0]
    digest = layer["digest"]
    if not digest.startswith("sha256:") or len(digest) != 71 or any(c not in "0123456789abcdef" for c in digest[7:]):
        raise ValueError("Malformed model layer digest")
    blob = root / "blobs" / digest.replace(":","-",1)
    if blob.stat().st_size != layer["size"]:
        raise ValueError(f"Model layer size mismatch: {tag}")
    vocab = audit.read_meta(blob)["tokenizer.ggml.tokens"]
    result = {letter:[i for i, token in enumerate(vocab) if token == letter] for letter in "ABCDEFG"}
    if not all(len(v) == 1 for v in result.values()) or len({v[0] for v in result.values()}) != 7:
        raise ValueError(f"Exact A-G vocabulary eligibility failed: {tag}: {result}")
    return {"manifest_sha256":expected, "model_layer":digest, "manifest_source":str(path),
            "exact_raw_vocab_ids":{k:v[0] for k,v in result.items()},
            "runtime_token_id_verified":False, "tensor_payload_rehashed":False}

def eligibility(env):
    archived = json.loads((BASE / "results/overnight/environment.json").read_text())
    if env["model_digests"] != archived["model_digests"]:
        raise ValueError("Current Ollama model digests differ from original E1B; do not mix versions")
    out = {}
    for model in MODELS:
        out[model] = model_vocab(args.models_dir, model, env["model_digests"][model])
        print(model, "PASS A-G", out[model]["exact_raw_vocab_ids"], flush=True)
    return out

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
        "dataset_revision": (DATASET / "dataset_revision.txt").read_text().strip(),
        "dataset_sha256": {p:hashlib.sha256((DATASET/p).read_bytes()).hexdigest() for p in ("opendecisions.jsonl","score.py","predict_letters.py","README.md")},
        "protocol": "e6-opendecisions-e1b-v1",
        "task_ids_sha256": sha256(dump([t["id"] for t in TASKS])),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "models": MODELS,
        "task_count": len(TASKS),
        "dependency_versions": {p: __import__("importlib.metadata", fromlist=["version"]).version(p) for p in ("ollama","pydantic","jinja2")},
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
    rows = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate record in {path}: {row['id']}")
        rows[row["id"]] = row
    return rows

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
    global TASKS, ALL_TASKS
    if command("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files changed in the E6 worktree; use a clean checkout")
    ALL_TASKS = load_tasks()
    TASKS = ALL_TASKS
    if SMOKE:
        # One task per type plus one seven-option task, deterministic and separate.
        picked = [next(t for t in ALL_TASKS if t["question"]["type"] == k)
                  for k in ("choice","noul","score")]
        seven = next(t for t in ALL_TASKS if len(z0.label_set(t)) == 7)
        TASKS = list({t["id"]:t for t in picked + [seven]}.values())
    env = environment()
    env["tokenizer_audit"] = eligibility(env)
    print(f"PREFLIGHT PASS: {len(MODELS)} models, {len(TASKS)} selected tasks, {len(TASKS)*len(MODELS)*len(METHODS)} decisions.", flush=True)
    if not args.run:
        print("No inference performed. Use --run only after E5B finishes.", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".runner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("An E6 runner is already using this output directory")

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
            known = {t["id"]:t for t in TASKS}
            for task_id, row in previous.items():
                if (task_id not in known or row["model"] != model or row["method"] != method
                    or str(row["expected"]) != str(known[task_id]["expected"])):
                    raise RuntimeError(f"Existing results do not match schedule: {path}: {task_id}")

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

            consecutive_errors = 0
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

                    row.update({k:task.get(k) for k in ("tier","language","label_source","group","topic","use_case")})
                    f.write(dump(row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    previous[task["id"]] = row
                    consecutive_errors = consecutive_errors + 1 if row["status"] == "error" else 0
                    if consecutive_errors >= 10:
                        raise RuntimeError(f"Ten consecutive inference errors; inspect {path} before resuming")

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

