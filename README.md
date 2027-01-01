# Kyrgyz Automatic Punctuation Restoration Benchmark

## Version 2.0 · corrected news data

Cite the [version 2.0 archive on Zenodo](https://doi.org/10.5281/zenodo.25859576) for the corrected benchmark. The five release files are identical on GitHub and Zenodo.

**Use [Kyrgyz_APR_2.0.zip](https://github.com/kadirseker00/kyrgyz-punctuation-benchmark/releases/download/v2.0/Kyrgyz_APR_2.0.zip) for new experiments.** The ZIP includes both processed text pools, ordered partitions, predictions, source attribution and verification tools. The automatically generated GitHub source archives omit the text pools.

The original news reader inferred a space as the CSV delimiter. We rebuilt the news pool and grouped splits after correcting the reader. The test still contains 1,250 articles, but its membership changed and its word count increased from 220,839 to 303,944. Wikipedia is unchanged. Read the [correction](CORRECTION.md) before comparing versions.

Extract the dataset ZIP into an empty directory and run the following from the extracted directory with Python 3.12.

```sh
python3 verify_dataset.py --rebuild
```

This recreates duplicate groups and ordered splits and checks the written scores without model downloads. The archive uses [the corrected manifest](data/processed/r6/canonical_r6.json) for both sources. Main training uses 3,200 documents per source. The unweighted XLM-R specialists average 88.92% macro-F1 on news and 86.92% on Wikipedia across three seeds. Period labels include ambiguous dots. No new human annotation of the written test was performed.

See the [dataset guide](dataset-v2/README.md), [checksums](dataset-v2/SHA256SUMS.txt) and [component licenses](dataset-v2/DATA_LICENSES.md). The legacy `canonical_v2.json` and reports below refer to release 1.0. Use the `r6_panel.py` runner in the new archive for version 2.0.

## Historical checkpoints from version 1.0

| Checkpoint | Training data | Hugging Face |
|---|---|---|
| KG-Punct-XLMR-News | 3,200 news documents | <https://huggingface.co/kadirseker/kg-punct-xlmr-news> |
| KG-Punct-XLMR-Wiki | 3,200 Wikipedia documents | <https://huggingface.co/kadirseker/kg-punct-xlmr-wiki> |
| KG-Punct-XLMR-Mixed | 3,200 + 3,200 documents | <https://huggingface.co/kadirseker/kg-punct-xlmr-mixed> |

These are standard `xlm-roberta-base` token-classification fine-tunes, trained for the earlier benchmark.
News and Mixed used the affected training pool. The Wiki model's transfer scores use the old news test. `model_cards/punctuate.py` restores punctuation with the benchmark's windowed inference:

```bash
pip install torch transformers
python model_cards/punctuate.py --model kadirseker/kg-punct-xlmr-mixed "бүгүн аба ырайы жылуу болот бирок кечинде жамгыр жаашы мүмкүн"
```

## Version 1.0 reference material

| Path | Contents |
|---|---|
| `src/kg_punctuation/` | data building and labeling, canonical v2 benchmark, models, scoring, overlap/rare-label/ASR analyses |
| `tests/` | unit and integration tests |
| `scripts/` | experiment runners and report generators |
| `data/processed/splits/canonical_v2.json` | canonical split manifest (ordered document IDs, duplicate groups, source hashes) |
| `reports/` | every reported number: main panel, seeds and bootstrap, learning curve, extended labels, overlap sensitivity, rare-label controls, ASR, error census |
| `paper/R3/reproducibility/` | provenance, Wikipedia attribution, frozen requirements, training configurations, checkpoint inventory, snapshot verifier |
| `model_cards/` | Hugging Face model cards and the inference script |

The frozen text pools (`data/processed/v2/*.jsonl`) and all archived word predictions (`experiments/`) are not in
this repository; they are in the reproduction archive on Zenodo, <https://doi.org/10.5281/zenodo.23959428>. Extracting that archive at
the repository root restores the full snapshot, which `paper/R3/reproducibility/verify_snapshot.py` checks file by
file.

## Reproducing version 1.0 in a separate checkout

Use the `v1.0` tag and the original archive in a separate directory for the commands below.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r paper/R3/reproducibility/requirements-frozen.txt
.venv/bin/python -m pip install --no-deps -e .
PYTHONPATH=src .venv/bin/python -m pytest -q
```

With the Zenodo archive extracted, the reported tables are regenerated from the archived predictions with:

```bash
export PYTHONPATH=src
.venv/bin/python paper/R3/reproducibility/verify_snapshot.py
.venv/bin/python -m kg_punctuation.overlap_sensitivity
.venv/bin/python scripts/analyze_r3_errors.py
.venv/bin/python scripts/report_r3_asr.py
.venv/bin/python scripts/report_r3_rare.py
```

`paper/R3/reproducibility/README.md` documents provenance, retraining commands, the speech evaluation and the known
limitations (the original Wikipedia dump date and the main panel's base-model revisions were not recorded, so
bit-identical retraining of the historical panel is not claimed).

## Licenses

Code: MIT (`LICENSE`). Data, derived data and model weights keep their source terms — News CC-BY-NC-4.0, Wikipedia
CC-BY-SA-4.0, released checkpoints CC-BY-NC-4.0; see `DATA_LICENSES.md`.

## Citation

```bibtex
@article{seker2026kgpunct,
  author  = {Abdulkadir {\c{S}}eker},
  title   = {Automatic Punctuation Restoration for Kyrgyz: A Two-Source Benchmark and Evaluation Study},
  journal = {ACM Transactions on Asian and Low-Resource Language Information Processing},
  year    = {2026},
  note    = {Under review}
}
```
