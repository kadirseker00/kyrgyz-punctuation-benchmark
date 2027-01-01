import csv
import json
from dataclasses import replace

import pytest

from kg_punctuation.data import build_sources as sources


def test_quoted_news_preserves_article_and_excludes_metadata(tmp_path, monkeypatch):
    p = tmp_path / "input.csv"
    p.write_text(
        '\ufefftext,source\r\n"Ал, ""келем"" деди.\r\nСен келесиңби?",24_kg\r\n'
        ",Empty_kg\r\nКүн ачык.,Kloop_kg\r\n",
        encoding="utf8",
    )
    rows = list(sources._iter_kyrgyznews(p))
    assert rows[0]["text"] == 'Ал, "келем" деди. Сен келесиңби?'
    assert rows[1]["text"] == ""
    assert rows[2]["source"] == "Kloop_kg"
    monkeypatch.setitem(sources.SOURCES, "kyrgyznews", replace(sources.SOURCES["kyrgyznews"], raw_path=p))
    out = tmp_path / "processed.jsonl"
    sources.build_source_dataset("kyrgyznews", min_tokens=2, label_set="extended", output_path=out)
    a, b = map(json.loads, out.read_text().splitlines())
    assert a["tokens"] == ["ал", "келем", "деди", "сен", "келесиңби"]
    assert a["labels"] == ["C", "S", "P", "S", "Q"]
    assert a["source"] == "24_kg" and b["document_id"] == "kyrgyznews_000002"
    assert b["tokens"] == ["күн", "ачык"]


@pytest.mark.parametrize(
    "bad",
    ["text;source\nx;y", "text,source\nx", "text,source\nx,y,z", 'text,source\n"x,y', "text,source\nx,"],
)
def test_malformed_news_rejected(tmp_path, bad):
    path = tmp_path / "broken.csv"
    path.write_text(bad)
    with pytest.raises((ValueError, csv.Error)):
        list(sources._iter_kyrgyznews(path))
