"""Évaluation de la génération façon Ragas : Faithfulness, Answer Relevance, Context Recall.

Pipeline par question : retrieval hybride (dense + BM25 -> RRF -> reranker, Top-5) -> réponse
générée par le LLM avec un prompt français strict -> trois métriques calculées par un LLM juge.

Les métriques suivent les définitions de Ragas (implémentation locale, sans la bibliothèque
`ragas`, pour garder des dépendances légères et un calcul explicable) :
  - Faithfulness     = affirmations de la réponse soutenues par les extraits / affirmations
  - Answer Relevance = similarité cosinus moyenne entre la question et 3 questions que le juge
                       reconstruit à partir de la réponse (0 si la réponse est évasive)
  - Context Recall   = phrases de la réponse de référence attribuables aux extraits / phrases

Configuration (.env) :
  LLM_PROVIDER            anthropic | openai | mistral | ollama (générateur)
  LLM_MODEL               modèle du générateur (défaut anthropic : claude-opus-5-5,
                          ollama : llama3.2:3b ; obligatoire pour openai et mistral)
  OLLAMA_BASE_URL         serveur Ollama local (défaut http://localhost:11434), sans clé
  RAGAS_JUDGE_PROVIDER    fournisseur du juge (défaut : LLM_PROVIDER)
  RAGAS_JUDGE_MODEL       modèle du juge (défaut : LLM_MODEL)
  RAGAS_EMBEDDING_MODEL   embeddings d'Answer Relevance (défaut : EMBEDDING_MODEL_NAME)
  ANTHROPIC_API_KEY / OPENAI_API_KEY / MISTRAL_API_KEY

Sans clé, le script s'arrête sans rien calculer (« non mesuré, aucune clé LLM »). Avec Ollama,
aucune clé n'est nécessaire. Limite à connaître : si le juge est le même petit modèle local que le
générateur, il s'évalue lui-même (biais d'auto-évaluation) ; ses notes doivent être contrôlées à
la main sur un échantillon avant d'être citées.
  python scripts/evaluate_ragas.py --collection bvmt_c128 --n 5
  python scripts/evaluate_ragas.py --collection bvmt_c128 --ids g14 g20 g25 g38 g41
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.llm import format_contexts  # noqa: E402  (partagé avec l'API)
from rag.config import get_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LLM = Callable[[str, str], str]  # (system, user) -> texte
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
           "mistral": "MISTRAL_API_KEY"}
KEYLESS = {"ollama"}  # LLM local : aucune clé
DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "ollama": "llama3.2:3b"}
MAX_OUTPUT_TOKENS = 1024
REFUSAL = "Le corpus ne permet pas de conclure."

GENERATION_SYSTEM = f"""Tu es un analyste financier qui répond en français.
Règles strictes :
1. Réponds UNIQUEMENT à partir des extraits fournis. N'utilise aucune connaissance extérieure.
2. Chaque phrase factuelle se termine par sa source au format [document, page], par exemple
   [BIAT_2024.pdf, p. 29]. Recopie les montants exactement, avec leur unité.
3. Si les extraits ne contiennent pas la réponse, réponds exactement : « {REFUSAL} »
4. Réponse courte : trois phrases au maximum."""

CLAIMS_PROMPT = """Découpe la réponse suivante en affirmations factuelles atomiques (une idée,
un chiffre par affirmation). Ignore les citations entre crochets.
Réponds uniquement en JSON : {"claims": ["...", "..."]}

Réponse : """

VERDICT_PROMPT = """Pour chaque affirmation, indique si elle est entièrement déductible des
extraits ci-dessous (1) ou non (0). Réponds uniquement en JSON :
{"verdicts": [1, 0, ...]} (même ordre et même nombre que les affirmations).

Extraits :
{contexts}

Affirmations :
{claims}"""

QUESTIONS_PROMPT = """Voici une réponse. Rédige {n} questions différentes, en français, auxquelles
cette réponse répond. Indique aussi si la réponse est évasive (« je ne sais pas », « le corpus
ne permet pas de conclure »...). Réponds uniquement en JSON :
{{"questions": ["...", "..."], "noncommittal": 0 ou 1}}

Réponse : {answer}"""

RECALL_PROMPT = """Découpe la réponse de référence en phrases ; pour chacune, indique si elle
peut être attribuée aux extraits (1) ou non (0). Réponds uniquement en JSON :
{{"sentences": ["...", "..."], "verdicts": [1, 0, ...]}}

Extraits :
{contexts}

Réponse de référence : {ground_truth}"""


# --------------------------------------------------------------------------- utilitaires
def parse_json(text: str) -> dict:
    """Premier objet JSON du texte (les modèles ajoutent parfois des ``` ou une phrase)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Réponse du juge sans JSON : {text[:200]!r}")
    return json.loads(match.group(0))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


# --------------------------------------------------------------------------- métriques
def generate_answer(llm: LLM, question: str, contexts: str) -> str:
    return llm(GENERATION_SYSTEM, f"Extraits :\n{contexts}\n\nQuestion : {question}").strip()


def faithfulness(judge: LLM, answer: str, contexts: str) -> float | None:
    """None si la réponse ne contient aucune affirmation (refus) : non défini, comme Ragas."""
    claims = parse_json(judge("Tu es un évaluateur rigoureux.", CLAIMS_PROMPT + answer))["claims"]
    if not claims:
        return None
    listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    verdicts = parse_json(judge(
        "Tu es un évaluateur rigoureux.",
        VERDICT_PROMPT.replace("{contexts}", contexts).replace("{claims}", listing),
    ))["verdicts"]
    if len(verdicts) != len(claims):
        raise ValueError("Le juge n'a pas rendu un verdict par affirmation")
    return sum(int(v) for v in verdicts) / len(claims)


def answer_relevance(
    judge: LLM, embed: Callable[[list[str]], list[list[float]]], question: str, answer: str,
    n: int = 3,
) -> float:
    data = parse_json(judge("Tu es un évaluateur rigoureux.",
                            QUESTIONS_PROMPT.format(n=n, answer=answer)))
    if int(data.get("noncommittal", 0)) or not data.get("questions"):
        return 0.0
    vectors = embed([question, *data["questions"]])
    return sum(cosine(vectors[0], v) for v in vectors[1:]) / (len(vectors) - 1)


def context_recall(judge: LLM, ground_truth: str, contexts: str) -> float:
    data = parse_json(judge("Tu es un évaluateur rigoureux.",
                            RECALL_PROMPT.format(contexts=contexts, ground_truth=ground_truth)))
    verdicts = data["verdicts"]
    return sum(int(v) for v in verdicts) / len(verdicts) if verdicts else 0.0


def evaluate_item(item: dict, hits: list[dict], llm: LLM, judge: LLM, embed) -> dict:
    contexts = format_contexts(hits)
    answer = generate_answer(llm, item["question"], contexts)
    errors: dict[str, str] = {}

    def measure(name: str, metric: Callable[[], float | None]) -> float | None:
        """Note non mesurée (None) et raison conservée si le juge répond hors format."""
        try:
            return metric()
        except (ValueError, KeyError, TypeError) as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"[:300]
            return None

    return {
        "id": item["id"],
        "question": item["question"],
        "answer": answer,
        "ground_truth": item["ground_truth"],
        "sources": [f"{h.get('doc_id')} p.{h.get('page')}" for h in hits],
        "faithfulness": measure("faithfulness", lambda: faithfulness(judge, answer, contexts)),
        "answer_relevance": measure(
            "answer_relevance", lambda: answer_relevance(judge, embed, item["question"], answer)),
        "context_recall": measure(
            "context_recall", lambda: context_recall(judge, item["ground_truth"], contexts)),
        "judge_errors": errors,
    }


def mean(values: list[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    return sum(defined) / len(defined) if defined else None


# --------------------------------------------------------------------------- fournisseurs
def missing_key(provider: str) -> str | None:
    """Nom de la variable de clé absente pour ce fournisseur, ou None si elle est renseignée."""
    if provider in KEYLESS:
        return None
    env = KEY_ENV.get(provider)
    if env is None:
        known = ", ".join([*KEY_ENV, *KEYLESS])
        raise ValueError(f"Fournisseur inconnu : {provider} (attendu : {known})")
    return None if os.getenv(env, "").strip() else env


def ollama_llm(model: str, base_url: str, json_mode: bool = False, client=None) -> LLM:
    """Appel non streamé à Ollama (/api/chat). `json_mode` force une sortie JSON (juge)."""
    if client is None:
        import httpx

        read = float(os.getenv("OLLAMA_TIMEOUT", "600"))
        client = httpx.Client(base_url=base_url, timeout=httpx.Timeout(10.0, read=read))

    def call(system: str, user: str) -> str:
        payload = {"model": model, "stream": False,
                   # num_predict : un petit modèle peut boucler sans fin en mode JSON
                   "options": {"temperature": 0, "num_predict": MAX_OUTPUT_TOKENS},
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        if json_mode:
            payload["format"] = "json"
        response = client.post("/api/chat", json=payload)
        response.raise_for_status()
        return response.json()["message"]["content"]

    return call


def make_llm(provider: str, model: str | None, json_mode: bool = False) -> LLM:
    """Client du SDK officiel de chaque fournisseur (import à la demande), ou Ollama local."""
    model = model or DEFAULT_MODEL.get(provider)
    if not model:
        raise ValueError(f"LLM_MODEL (ou RAGAS_JUDGE_MODEL) est obligatoire pour {provider}")
    if provider == "ollama":
        return ollama_llm(model, os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                          json_mode)
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def call(system: str, user: str) -> str:
            response = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "refusal":
                raise RuntimeError(f"Refus du modèle ({model})")
            return "".join(b.text for b in response.content if b.type == "text")

        return call
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()

        def call(system: str, user: str) -> str:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            return response.choices[0].message.content or ""

        return call
    if provider == "mistral":
        from mistralai import Mistral

        client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

        def call(system: str, user: str) -> str:
            response = client.chat.complete(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            return response.choices[0].message.content or ""

        return call
    raise ValueError(f"Fournisseur inconnu : {provider}")


# --------------------------------------------------------------------------- main
def results_table(rows: list[dict]) -> str:
    def fmt(v: float | None) -> str:
        return "n/d" if v is None else f"{v:.2f}"

    lines = ["| Question | Faithfulness | Answer Relevance | Context Recall |",
             "| :--- | :-: | :-: | :-: |"]
    for r in rows:
        lines.append(f"| {r['id']} | {fmt(r['faithfulness'])} | {fmt(r['answer_relevance'])} "
                     f"| {fmt(r['context_recall'])} |")
    lines.append(f"| **Moyenne** | {fmt(mean([r['faithfulness'] for r in rows]))} | "
                 f"{fmt(mean([r['answer_relevance'] for r in rows]))} | "
                 f"{fmt(mean([r['context_recall'] for r in rows]))} |")
    counts = [sum(r[m] is not None for r in rows)
              for m in ("faithfulness", "answer_relevance", "context_recall")]
    lines.append("| Notes valides | " + " | ".join(f"{c}/{len(rows)}" for c in counts) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--collection")
    parser.add_argument("--n", type=int, default=5, help="nombre de questions (défaut 5)")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "docs" / "journaux" / "ragas_results.json"))
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    judge_provider = os.getenv("RAGAS_JUDGE_PROVIDER", provider).lower()
    missing = {p: missing_key(p) for p in {provider, judge_provider}}
    missing = [env for env in missing.values() if env]
    if missing:
        print(f"Ragas : non mesuré, aucune clé LLM ({', '.join(missing)} vide dans .env).")
        sys.exit(2)

    import gc

    from app.services.rag_engine import HybridRAGEngine

    items = json.loads(Path(args.golden).read_text("utf-8"))
    items = [i for i in items if i["id"] in args.ids] if args.ids else items[: args.n]
    llm = make_llm(provider, os.getenv("LLM_MODEL"))
    judge = make_llm(judge_provider, os.getenv("RAGAS_JUDGE_MODEL") or os.getenv("LLM_MODEL"),
                     json_mode=True)
    engine = HybridRAGEngine(collection_name=args.collection)

    # 1) Retrieval de toutes les questions, puis libération du reranker : sur une machine de
    #    8 Go, bge-m3 + reranker + LLM local ne tiennent pas en mémoire en même temps.
    retrieved = [(item, engine.search_with_trace(item["question"], 5)["final"]) for item in items]
    engine._reranker._model = None
    gc.collect()
    # Answer Relevance réutilise l'embedder du moteur (pas de 2e copie de bge-m3 en mémoire)
    custom = os.getenv("RAGAS_EMBEDDING_MODEL")
    if custom and custom != get_settings().embedding_model:
        from rag.embeddings import Embedder

        embed = Embedder(custom).encode
    else:
        embed = engine.embedder.encode

    # 2) Génération puis notation par le juge
    rows = []
    for item, hits in retrieved:
        rows.append(evaluate_item(item, hits, llm, judge, embed))
        print(f"[{len(rows)}/{len(retrieved)}] {item['id']} : {rows[-1]['answer'][:120]}",
              rows[-1]["judge_errors"] or "", flush=True)
        # Écrit après chaque question : une interruption ne perd pas les notes déjà obtenues
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
    print("\n" + results_table(rows))
    print(f"Détail écrit : {args.out}")


if __name__ == "__main__":
    main()
