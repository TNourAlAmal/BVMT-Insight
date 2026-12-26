"""Contrôle statique : aucun appel bloquant directement dans une `async def` de app/.

Signalé : time.sleep, requests.*, psycopg2, et les appels synchrones du moteur / des modèles
(search_with_trace, encode, predict, rerank, get_collection, scroll, search...) qui ne passent pas
par asyncio.to_thread / run_in_threadpool. Usage : python scripts/check_async.py  (code 1 si échec)
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKING_DOTTED = {"time.sleep", "requests.get", "requests.post", "requests.request",
                   "psycopg2.connect", "subprocess.run"}
BLOCKING_MODULES = {"requests", "psycopg2"}
BLOCKING_METHODS = {"search_with_trace", "search_hybrid_and_rerank", "dense_search",
                    "sparse_search", "initialize_bm25_index", "rerank", "get_collection",
                    "scroll", "upsert"}
MODEL_METHODS = {"encode", "predict"}  # signalés seulement sur un objet modèle (pas str.encode)
MODEL_HINTS = ("embedder", "model", "reranker", "encoder")
OFFLOADERS = {"to_thread", "run_in_threadpool", "run_in_executor"}


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    return ""


class Checker(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.problems: list[str] = []
        self.async_depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        saved, self.async_depth = self.async_depth, 0  # une def synchrone imbriquée est hors boucle
        self.generic_visit(node)
        self.async_depth = saved

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.async_depth += 1
        self.generic_visit(node)
        self.async_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] in BLOCKING_MODULES:
                self.problems.append(f"{self.path}:{node.lineno} import {alias.name}")

    def visit_Call(self, node: ast.Call) -> None:
        name = dotted(node.func)
        if name.split(".")[-1] in OFFLOADERS:
            return  # les arguments sont exécutés dans un thread : rien à signaler dessous
        if self.async_depth:
            method = name.split(".")[-1]
            receiver = name.rsplit(".", 1)[0].lower() if "." in name else ""
            on_model = method in MODEL_METHODS and any(h in receiver for h in MODEL_HINTS)
            if name in BLOCKING_DOTTED or method in BLOCKING_METHODS or on_model:
                self.problems.append(f"{self.path}:{node.lineno} appel bloquant {name}()")
        self.generic_visit(node)


def main() -> int:
    problems: list[str] = []
    files = sorted((ROOT / "app").rglob("*.py"))
    for path in files:
        if path.name == "rag_engine.py":  # moteur synchrone par conception (aucune async def)
            continue
        checker = Checker(path.relative_to(ROOT))
        checker.visit(ast.parse(path.read_text("utf-8")))
        problems += checker.problems
    for line in problems:
        print(line)
    print(f"{len(files)} fichiers analysés, {len(problems)} appel(s) bloquant(s) en async.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
