"""Run named experiments only on the corrected R6 split, never in the R5 tree."""

import argparse
import json

from kg_punctuation import main_panel_v2 as panel
from kg_punctuation.benchmark_v2 import ROOT, Benchmark


def main():
    panel.OUT = ROOT / "experiments/r6"
    manifest = ROOT / "data/processed/r6/canonical_r6.json"
    bench = Benchmark(manifest)
    if bench.manifest["version"] != "r6-csv-corrected":
        raise ValueError("Expected R6 manifest")
    jobs = panel.jobs()
    for key in ("news", "wiki"):
        src = "kyrgyznews" if key == "news" else "wikipedia_ky"
        for encoder in panel.ENCODERS:
            for seed in [42, 43, 44] if encoder == "xlmr" else [42]:
                name = f"{encoder}_{key}_unweighted" + ("" if seed == 42 else f"_s{seed}")
                jobs[name] = lambda b, n=name, s=src, e=encoder, k=seed: panel.run_encoder(
                    n, e, {s: 3200}, b, save_model=e == "xlmr" and k == 42, seed=k, loss_weighting="none"
                )
    for budget in (250, 1000, 2500, 5000, 10000, 13000):
        for seed in [42, 43, 44] if budget in (250, 1000) else [42]:
            name = f"xlmr_news_unweighted_{budget}" + ("" if seed == 42 else f"_s{seed}")
            jobs[name] = lambda b, n=name, k=budget, sd=seed: panel.run_encoder(
                n, "xlmr", {"kyrgyznews": k}, b, False, seed=sd, loss_weighting="none"
            )
    for size in (1600, 3200):
        name = "xlmr_mixed_unweighted" if size == 3200 else "xlmr_mixed_matched_unweighted"
        jobs[name] = lambda b, n=name, k=size: panel.run_encoder(
            n, "xlmr", {s: k for s in panel.SOURCES}, b, True, loss_weighting="none"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", choices=sorted(jobs))
    for job in parser.parse_args().jobs:
        folder = panel.OUT / job
        if (folder / "scores.json").exists():
            meta = json.loads((folder / "metadata.json").read_text())
            if any(
                meta["manifest_sha256"][s] != bench.manifest["sources"][s]["sha256"] for s in panel.SOURCES
            ):
                raise ValueError("Different input data in existing job " + job)
            print("Already scored", job)
            continue
        panel.log("R6 START " + job)
        jobs[job](bench)
        panel.log("R6 DONE " + job)


if __name__ == "__main__":
    main()
