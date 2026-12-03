"""Aide à la validation humaine du jeu de référence (lecture seule).

Pour chaque question : la question, la réponse attendue (`ground_truth`), l'extrait exact
(`answer_snippet`) et le passage de la page attendue du PDF où il apparaît, encadré par >>> <<<.
Le relecteur vérifie à la main et passe lui-même `validated` à true dans le JSON :
ce script n'écrit JAMAIS dans data/benchmark_golden.json.

  python scripts/review_golden.py                       # toutes les questions
  python scripts/review_golden.py --ids g14 g20         # quelques questions
  python scripts/review_golden.py --out docs/revue_golden.md   # fiche de relecture Markdown
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.retrieval import normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def excerpt(page_text: str, snippet: str, width: int = 250) -> str | None:
    """Passage autour de `snippet` (texte d'origine, accents conservés), ou None si absent.

    Recherche d'abord l'extrait tel quel (espaces normalisés), puis sans casse ni accents :
    `normalize_text` peut changer la longueur, on compare donc caractère par caractère.
    """
    text, target = _collapse(page_text), _collapse(snippet)
    at = text.find(target)
    if at < 0:
        folded = [normalize_text(ch) for ch in text]
        flat = "".join(folded)
        wanted = _collapse(normalize_text(target))
        flat_at = flat.find(wanted)
        if flat_at < 0:
            return None
        # remonte de la position dans le texte replié à la position dans le texte d'origine
        consumed, at = 0, 0
        while at < len(folded) and consumed + len(folded[at]) <= flat_at:
            consumed += len(folded[at])
            at += 1
        end, consumed = at, 0
        while end < len(folded) and consumed < len(wanted):
            consumed += len(folded[end])
            end += 1
    else:
        end = at + len(target)
    start, stop = max(0, at - width), min(len(text), end + width)
    return (
        ("…" if start else "") + text[start:at] + " >>> " + text[at:end] + " <<< "
        + text[end:stop] + ("…" if stop < len(text) else "")
    )


def review_item(item: dict, pages: dict[int, str], width: int) -> str:
    lines = [
        f"## {item['id']} ({item.get('type', '?')}{', piège' if item.get('trap') else ''})",
        f"- **Question :** {item['question']}",
        f"- **Réponse attendue :** {item['ground_truth']}",
        f"- **Extrait exact cherché :** `{item['answer_snippet']}`",
        f"- **Pages attendues (numérotation de l'extrait) :** {item['expected_pages']}",
        f"- **validated :** {item.get('validated')}",
    ]
    for page in item["expected_pages"]:
        found = excerpt(pages.get(page, ""), item["answer_snippet"], width)
        lines.append(f"\n**Page {page} :** " + (found or "⚠️ extrait introuvable sur cette page"))
    lines.append("\n**À vérifier :** la réponse attendue répond-elle à la question, d'après "
                 "ce passage ? [ ] oui  [ ] non  Remarque : ______")
    return "\n".join(lines)


def main() -> None:
    from rag.parsing import parse_pdf

    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--width", type=int, default=250, help="caractères de contexte")
    parser.add_argument("--out", help="écrit aussi la fiche de relecture dans ce fichier")
    args = parser.parse_args()

    items = json.loads(Path(args.golden).read_text("utf-8"))
    if args.ids:
        items = [i for i in items if i["id"] in args.ids]
    cache: dict[str, dict[int, str]] = {}
    blocks = []
    for item in items:
        pdf = item.get("pdf")
        if pdf not in cache:
            path = ROOT / pdf if pdf else None
            cache[pdf] = (
                {p.page: p.text for p in parse_pdf(path, enable_ocr=False)}
                if path and path.exists() else {}
            )
        blocks.append(review_item(item, cache[pdf], args.width))
    validated = sum(1 for i in items if i.get("validated"))
    report = (
        f"# Relecture du jeu de référence ({len(items)} questions, {validated} validées)\n\n"
        + "\n\n".join(blocks) + "\n"
    )
    print(report)
    if args.out:
        Path(args.out).write_text(report, "utf-8")
        print(f"Fiche écrite : {args.out}")


if __name__ == "__main__":
    main()
