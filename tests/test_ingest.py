"""La limite de tokens est appliquée par défaut à l'ingestion et `--no-token-limit` la coupe."""
from types import SimpleNamespace

import pytest

pytest.importorskip("qdrant_client")

from scripts import ingest  # noqa: E402


def _words(text: str) -> int:
    return len(text.split())


FAKE_EMBEDDER = SimpleNamespace(count_tokens=_words, max_seq_length=10)


def _corpus(tmp_path):
    (tmp_path / "biat_2024.txt").write_text(" ".join(f"mot{i}" for i in range(200)), "utf-8")
    return tmp_path


def test_token_limit_is_on_by_default_and_off_with_flag():
    assert ingest.parse_args([]).no_token_limit is False
    assert ingest.parse_args(["--no-token-limit"]).no_token_limit is True
    assert ingest.token_limit_fit(FAKE_EMBEDDER, enabled=False) is None
    assert ingest.token_limit_fit(FAKE_EMBEDDER, enabled=True) is not None


def test_collect_points_respects_the_limit_only_when_enabled(tmp_path):
    raw = _corpus(tmp_path)
    fit = ingest.token_limit_fit(FAKE_EMBEDDER, enabled=True)
    limited = ingest.collect_points(raw, 32, 4, 128, fit)
    raw_points = ingest.collect_points(raw, 32, 4, 128, None)
    assert all(_words(text) <= 10 for _, text, _ in limited)
    assert any(_words(text) > 10 for _, text, _ in raw_points)
    assert len(limited) > len(raw_points)
    assert len({pid for pid, _, _ in limited}) == len(limited)  # ID uniques après redécoupage
