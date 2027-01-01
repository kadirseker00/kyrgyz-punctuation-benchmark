# Kyrgyz Automatic Punctuation Restoration Benchmark 2.0

This version replaces the news portion of [version 1.0](https://doi.org/10.5281/zenodo.23959428). Its CSV reader now preserves quoted commas, embedded newlines and article boundaries. Only the text field enters the model. The Wikipedia pool and its partition are unchanged. See [CORRECTION.md](CORRECTION.md) before comparing versions.

## Start here

Extract `Kyrgyz_APR_2.0.zip` into an empty directory. From the directory containing this file, run the following with Python 3.12. The check needs no model weights, network or third-party packages.

```sh
python3 verify_dataset.py
```

This checks file digests, record counts, test order, duplicate-group separation, token and label correspondence, Wikipedia attribution and numerical consistency of the written predictions. To regenerate the groups and splits from the included pools, run `python3 verify_dataset.py --rebuild`. To verify extraction from the original news distribution as well, add `--raw-news /path/to/KG_news_256k.csv`. Use the exact revision in `input_provenance.json`.

## Data layout

| Source | Pool | Exact duplicates removed | Training pool | Validation | Test | Test words |
|---|---:|---:|---:|---:|---:|---:|
| Kyrgyz news | 20,000 | 205 | 18,045 | 500 | 1,250 | 303,944 |
| Kyrgyz Wikipedia | 5,000 | 1 | 3,249 | 500 | 1,250 | 443,185 |

Use the ordered IDs in `data/processed/r6/canonical_r6.json` for **both** sources. Each source's `data_file` points to a UTF-8 JSON Lines pool. The unchanged Wikipedia file retains its historical directory name `v2`. The old `canonical_v2.json` belongs to release 1.0 and must not be used here. The `code_commit` field records the development baseline at build time. The bundled source files and their SHA-256 digests identify the actual snapshot used for this release.

Each record has `document_id`, `source_id`, `source`, `domain`, `title`, `script`, `tokens` and `labels`. Read `tokens` and `labels` in parallel. Each label describes the gap after the corresponding word. S means unmarked, C comma, P period, Q question mark and E exclamation mark. The three-class view maps Q and E to P. A period may occur inside a number or after an initial. These are source-derived marks without independent linguistic annotation.

The retained news pool contains 8,689 Sputnik, 6,000 Kloop and 5,311 24.kg articles in file order. Article dates are unavailable. Wikipedia pages follow dump order. Both sources use the first eligible records of at least 20 words. The split uses connected groups of related documents, shuffled with seed 42. The main training budget uses the first 3,200 training documents per source. Never join old and new news records by document ID alone.

```python
import json
from pathlib import Path

manifest = json.loads(Path('data/processed/r6/canonical_r6.json').read_text(encoding='utf-8'))
news = manifest['sources']['kyrgyznews']
with open(news['data_file'], encoding='utf-8') as stream:
    pool = {doc['document_id']: doc for doc in map(json.loads, stream)}
test = [pool[key] for key in news['splits']['test']]
assert sum(len(doc['tokens']) for doc in test) == 303944
```

## Experiments

`written_scores/` contains the reference and prediction streams, exclusion masks, scores and a standalone verifier. `training_configurations.json` lists the training settings for the core runs. Across seeds 42, 43 and 44 the unweighted source-specific XLM-R models average 88.92% macro-F1 on news and 86.92% on Wikipedia. The two automatic period screens are sensitivity checks. Neither measures the true frequency of nonfinal dots.

To rerun the core training example, install the packages in `requirements-frozen.txt` in a fresh Python 3.12 environment. The base models must be available locally or through their upstream repositories. Use the specified runner, which passes the corrected manifest explicitly. The historical defaults of `benchmark_v2` refer to the earlier split. Hardware and library versions can affect training.

```sh
export PYTHONPATH=src
python -m pytest -q tests/test_r6_news.py
python scripts/r6_panel.py xlmr_news_unweighted xlmr_wiki_unweighted
```

This release covers the written benchmark. It excludes raw dumps, audio, private transcripts, individual judgments and model weights. Historical News and Mixed model weights trained on version 1.0 are unsuitable for reproducing the corrected news results. Never score a model trained on the original news partition against the rebuilt test without ruling out training overlap.

## Attribution

Abdulkadir Şeker, *Automatic Punctuation Restoration for Kyrgyz: A Two-Source Benchmark and Evaluation Study*. Cite the specific dataset version used. See `DATA_LICENSES.md`, `input_provenance.json` and `wikipedia_attribution.csv` for source credits, terms and changes.
