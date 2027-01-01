"""Five-label R6 news training and validation-only decision offsets."""

import argparse
import hashlib
import json
from pathlib import Path

from kg_punctuation import r4_thresholds
from kg_punctuation.benchmark_v2 import ROOT, Benchmark
from kg_punctuation.hf_generic_experiment import run_hf_experiment

REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MANIFEST = ROOT / "data/processed/r6/canonical_r6.json"
OUT = ROOT / "experiments/r6"
OPTIONS = {
    "none": {"loss_weighting": "none"},
    "inverse_frequency": {"loss_weighting": "inverse_frequency"},
    "focal": {"loss_weighting": "focal", "focal_gamma": 2.0},
    "oversample": {
        "loss_weighting": "none",
        "sampler": "rare_oversample",
        "oversample_factor": 5.0,
        "oversample_labels": ("Q", "E"),
    },
}


def run(objective):
    bench = Benchmark(MANIFEST)
    if bench.manifest["version"] != "r6-csv-corrected":
        raise ValueError("Wrong data version")
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    folder = OUT / "extended" / objective
    runs = [
        p.parent
        for p in folder.glob("*/metadata.json")
        if json.loads(p.read_text())["benchmark"]["manifest_sha256"] == digest
    ]
    if len(runs) > 1:
        raise ValueError("Multiple completed runs for this objective")
    if not runs:
        result = run_hf_experiment(
            ROOT / bench.manifest["sources"]["kyrgyznews"]["data_file"],
            folder,
            model_id="xlm-roberta-base",
            max_length=128,
            batch_size=8,
            epochs=3,
            learning_rate=3e-5,
            seed=42,
            label_set="extended",
            manifest_path=MANIFEST,
            source="kyrgyznews",
            train_documents=3200,
            revision=REVISION,
            run_name=f"r6_{objective}_news",
            **OPTIONS[objective],
        )
        runs = [Path(result["output_dir"])]
    meta = json.loads((runs[0] / "metadata.json").read_text())
    if meta["model_revision"] != REVISION or meta["benchmark"]["manifest_sha256"] != digest:
        raise ValueError("Unexpected base checkpoint or split")
    metrics = r4_thresholds.run(
        "kyrgyznews",
        OUT / "thresholds" / objective,
        model_path=runs[0] / "models/hf_model",
        manifest_path=MANIFEST,
    )
    report = ROOT / f"reports/r6/extended_news_{objective}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(dict(manifest=digest, model_revision=REVISION, **metrics), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objective", choices=OPTIONS)
    run(parser.parse_args().objective)
