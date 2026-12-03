import json
from pathlib import Path

from scripts.review_golden import excerpt, review_item

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "benchmark_golden.json"


def test_excerpt_marks_snippet_and_keeps_accents():
    page = "Début.\nLe loyer   mensuel est de 69.000 dinars H.TVA. Fin de la note."
    out = excerpt(page, "69.000 dinars H.TVA.", width=10)
    assert ">>> 69.000 dinars H.TVA. <<<" in out
    assert out.startswith("…")


def test_excerpt_ignores_case_and_accents_when_needed():
    out = excerpt("Le Résultat NET de l'exercice", "resultat net", width=5)
    assert ">>> Résultat NET <<<" in out
    assert excerpt("rien à voir", "HEXAGONE") is None


def test_review_item_never_touches_validated():
    item = {"id": "g0", "question": "Q ?", "ground_truth": "R", "answer_snippet": "abc",
            "expected_pages": [2], "validated": False}
    before = json.dumps(item, sort_keys=True)
    text = review_item(item, {2: "x abc y"}, 5)
    assert ">>> abc <<<" in text and "validated :** False" in text
    assert json.dumps(item, sort_keys=True) == before


def test_script_source_never_writes_the_golden_file():
    source = (Path(__file__).resolve().parents[1] / "scripts" / "review_golden.py").read_text(
        "utf-8"
    )
    assert "args.golden).write_text" not in source and '"validated"] =' not in source
