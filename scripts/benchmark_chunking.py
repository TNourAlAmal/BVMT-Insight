"""Compare des collections (tailles de chunk différentes) sur le jeu de référence, au niveau page.

Recherche dense seule (Top-5) : un résultat est correct si son document ET sa page figurent
dans `expected_pages`. Prérequis : une collection par taille de chunk, par exemple
  python scripts/ingest.py --raw-dir data/raw_biat_136_200_test --collection bvmt_c64 \
      --child-words 64 --overlap 8 --parent-words 256 --recreate
  python scripts/ingest.py --raw-dir data/raw_biat_136_200_test --collection bvmt_c128 \
      --child-words 128 --overlap 16 --parent-words 512 --recreate
Puis :
  python scripts/benchmark_chunking.py --collections bvmt_c64 bvmt_c128 --docs BIAT_2024
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import get_settings  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402
from rag.retrieval import point_to_hit  # noqa: E402
from scripts.evaluate_golden import first_rank, load_golden, summarize  # noqa: E402
from scripts.search_test import search  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def evaluate_collection(
    collection: str, items: list[dict], embedder: Embedder, top_k: int = 5
) -> dict[str, float]:
    ranks = []
    for item in items:
        points = search(item["question"], top_k, collection, None, embedder)
        ranks.append(first_rank([point_to_hit(p, "score_dense") for p in points], item))
    return summarize(ranks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collections", nargs="+", required=True)
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--docs", nargs="+", help="ne garder que les questions de ces documents")
    args = parser.parse_args()

    items = load_golden(Path(args.golden))
    if args.docs:
        items = [i for i in items if i["expected_doc"] in args.docs]
    embedder = Embedder(get_settings().embedding_model)
    print(f"{len(items)} questions, recherche dense seule, Top-5, niveau page\n")
    print("| Collection | Hit@1 | Hit@5 | MRR@5 |\n| :--- | :-: | :-: | :-: |")
    for name in args.collections:
        m = evaluate_collection(name, items, embedder)
        print(f"| {name} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | {m['mrr']:.2f} |")


if __name__ == "__main__":
    main()
