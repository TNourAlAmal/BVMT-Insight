import json
from pathlib import Path

from scripts.evaluate_golden import first_rank, is_hit, summarize

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "benchmark_golden.json"


def test_golden_file_is_well_formed_and_big_enough():
    items = json.loads(GOLDEN.read_text("utf-8"))
    assert len(items) >= 15
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for item in items:
        for key in ("question", "ground_truth", "answer_snippet", "expected_doc", "lang"):
            assert item[key]
        assert item["expected_pages"] and all(isinstance(p, int) for p in item["expected_pages"])
        assert item["lang"] in {"fr", "ar"}


def test_hit_is_page_level_and_doc_level():
    item = {"expected_doc": "d", "expected_pages": [8, 9]}
    assert is_hit({"doc_id": "d", "page": 8}, item)
    assert not is_hit({"doc_id": "d", "page": 10}, item)
    assert not is_hit({"doc_id": "other", "page": 8}, item)


def test_first_rank_and_summary():
    item = {"expected_doc": "d", "expected_pages": [3]}
    ranking = [{"doc_id": "d", "page": 1}, {"doc_id": "d", "page": 3}]
    assert first_rank(ranking, item) == 2
    assert first_rank(ranking, item, k=1) is None
    stats = summarize([1, 2, None])
    assert stats["hit@1"] == 1 / 3 and stats["hit@5"] == 2 / 3
    assert abs(stats["mrr"] - 0.5) < 1e-9


def test_mrr_uses_the_same_top5_cutoff_for_every_mode():
    # Un rang 7 (dense Top-20) ne doit pas rapporter de points face au reranker (Top-5).
    stats = summarize([7, None])
    assert stats["hit@5"] == 0 and stats["mrr"] == 0
    assert abs(summarize([5])["mrr"] - 0.2) < 1e-9


def test_per_item_table_shows_rank_and_top_page_per_mode():
    from scripts.evaluate_golden import item_row, per_item_table

    item = {"id": "g9", "question": "Q", "expected_doc": "d", "expected_pages": [3],
            "type": "tableau", "trap": True}
    trace = {"dense": [{"page": 1}], "sparse": [{"page": 3}], "fused": [], "final": [{"page": 3}]}
    row = item_row(item, trace, {"dense": None, "sparse": 1, "rrf": None, "rerank": 1})
    table = per_item_table([row])
    assert "| g9 | tableau* | [3] | - (p.1) | 1 (p.3) | - (-) | 1 (p.3) |" in table
