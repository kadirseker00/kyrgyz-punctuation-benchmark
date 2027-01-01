"""T23 part C: validation-selected, signed Q/E decision offsets for any five-label checkpoint.

Extends the T18 penalty-only grid (``rare_calibration``) to signed offsets, because unweighted and
focal models under-predict exclamations while the inverse-frequency model over-predicts them.
An offset is added to the Q/E logits (positive = boost). Selection reads validation only and is
written to disk before test logits are scored.

    PYTHONPATH=src .venv/bin/python -m kg_punctuation.r4_thresholds --model DIR --source S --output DIR
    PYTHONPATH=src .venv/bin/python -m kg_punctuation.r4_thresholds --logits DIR --source S --output DIR
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from kg_punctuation.benchmark_v2 import Benchmark, DEFAULT_MANIFEST, score, write_predictions
from kg_punctuation.rare_calibration import LABELS, class_metrics

GRID = (-8., -6., -4., -3., -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 3., 4., 6., 8.)


def select_signed_offsets(validation_logits: np.ndarray, validation_gold: np.ndarray, grid=GRID) -> dict:
    """Best five-label validation macro-F1; ties prefer the smallest |q|+|e|, then |q|, then q."""
    if validation_logits.shape != (len(validation_gold), len(LABELS)) or not len(validation_gold):
        raise ValueError("Validation scores must be a nonempty [words, 5] array")
    if not np.isfinite(validation_logits).all() or 0. not in grid:
        raise ValueError("Scores must be finite and the grid must contain 0")
    trials = []
    for q, e in itertools.product(grid, repeat=2):
        predicted = (validation_logits + np.asarray([0, 0, 0, q, e])).argmax(axis=1)
        trials.append({"q_offset": q, "e_offset": e,
                       "validation_macro_f1": class_metrics(validation_gold, predicted)["macro_f1"]})
    best = max(trials, key=lambda r: (r["validation_macro_f1"], -abs(r["q_offset"]) - abs(r["e_offset"]),
                                      -abs(r["q_offset"]), -abs(r["e_offset"]), -r["q_offset"], -r["e_offset"]))
    return {"selection_split": "validation", "objective": "five-label macro-F1", "sign": "added to Q/E logits",
            "grid": list(grid), "selected": best, "trials": trials}


def apply_offsets(logits: np.ndarray, selected: dict) -> np.ndarray:
    return (logits + np.asarray([0, 0, 0, selected["q_offset"], selected["e_offset"]])).argmax(axis=1)


def _logits(model_path: Path | None, logits_dir: Path | None, benchmark: Benchmark, source: str, output: Path):
    validation = benchmark.documents(source, "validation", "extended")
    test = benchmark.documents(source, "test", "extended")
    vgold = np.asarray([LABELS.index(label) for doc in validation for label in doc["labels"]])
    if logits_dir is not None:  # reuse cached logits (e.g. the T18 weighted checkpoints)
        cached = np.load(logits_dir / "validation_logits.npz")
        if not np.array_equal(cached["gold"], vgold):
            raise ValueError("Cached validation gold does not match the manifest")
        return validation, test, vgold, cached["logits"], lambda: np.load(logits_dir / "test_logits.npz")["logits"]
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from kg_punctuation.rare_calibration import infer_logits

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_path).to(device)
    vlogits = infer_logits(model, tokenizer, validation, device)
    np.savez_compressed(output / "validation_logits.npz", logits=vlogits, gold=vgold)

    def test_logits():
        values = infer_logits(model, tokenizer, test, device)
        np.savez_compressed(output / "test_logits.npz", logits=values)
        return values
    return validation, test, vgold, vlogits, test_logits


def run(source: str, output: Path, model_path: Path | None = None, logits_dir: Path | None = None,
        *, manifest_path: Path = DEFAULT_MANIFEST) -> dict:
    if (model_path is None) == (logits_dir is None):
        raise ValueError("Give exactly one of model_path or logits_dir")
    output.mkdir(parents=True, exist_ok=True)
    benchmark = Benchmark(manifest_path)
    _, test, vgold, vlogits, load_test = _logits(model_path, logits_dir, benchmark, source, output)
    selection = select_signed_offsets(vlogits, vgold)
    selection.update(source=source, model_path=str(model_path) if model_path else None,
                     logits_dir=str(logits_dir) if logits_dir else None,
                     manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                     code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    selection_path = output / "validation_selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")  # persisted before any test scoring
    logits = load_test()
    if logits.shape != (sum(len(doc["labels"]) for doc in test), len(LABELS)):
        raise ValueError("Test logits do not cover the test split")
    result = {"selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
              "selected": selection["selected"], "conditions": {}}
    for condition, ids in (("raw", logits.argmax(axis=1)),
                           ("signed_offsets", apply_offsets(logits, selection["selected"]))):
        predictions, start = [], 0
        for doc in test:
            end = start + len(doc["labels"])
            predictions.append([LABELS[int(i)] for i in ids[start:end]])
            start = end
        path = output / f"predictions_{condition}.csv"
        write_predictions(path, test, predictions)
        result["conditions"][condition] = score(path, benchmark, source, view="extended")
        result["conditions"][condition]["prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"source": source, "selected": selection["selected"],
                      "macro_f1": {k: v["macro_f1"] for k, v in result["conditions"].items()}}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument("--logits", type=Path)
    parser.add_argument("--source", choices=("kyrgyznews", "wikipedia_ky"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output, args.model, args.logits)
