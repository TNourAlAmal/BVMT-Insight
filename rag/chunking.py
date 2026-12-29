"""Chunking Parent-Document : enfants vectorisés, parents donnés au LLM.

Les tailles sont exprimées en MOTS (approximation simple d'un nombre de tokens).
Un tableau forme d'abord un seul chunk (son parent complet). `enforce_token_limit` découpe ensuite
tout chunk dépassant la limite de tokens du modèle d'embeddings : texte par fenêtres de mots,
tableaux par groupes de lignes avec l'en-tête répétée. Sans cela, la fin d'un chunk trop long
n'est pas vectorisée et les chiffres qu'elle contient ne sont jamais retrouvés.
"""
from collections.abc import Callable
from dataclasses import dataclass, replace

from rag.parsing import PageContent


@dataclass
class Chunk:
    text: str          # texte de l'enfant : c'est lui qui est vectorisé
    parent_text: str   # contexte large renvoyé au LLM
    page: int
    chunk_index: int
    chunk_type: str    # "text" | "table"
    lang: str = "unknown"
    extraction_mode: str = "native"


def split_words(text: str, size: int, overlap: int = 0) -> list[str]:
    """Découpe en fenêtres glissantes de `size` mots avec `overlap` mots de recouvrement."""
    if size <= 0:
        raise ValueError("size doit être > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap doit être dans [0, size[")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return pieces


def build_chunks(
    pages: list[PageContent],
    child_words: int = 128,
    overlap: int = 16,
    parent_words: int = 512,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in pages:
        for parent in split_words(page.text, parent_words, 0):
            for child in split_words(parent, child_words, overlap):
                chunks.append(
                    Chunk(
                        child,
                        parent,
                        page.page,
                        index,
                        "text",
                        page.lang,
                        page.extraction_mode,
                    )
                )
                index += 1
        for table in page.tables:
            chunks.append(
                Chunk(
                    table,
                    table,
                    page.page,
                    index,
                    "table",
                    page.lang,
                    page.extraction_mode,
                )
            )
            index += 1
    return chunks


def _fit_text(text: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    words = text.split()
    ratio = max(count_tokens(text) / len(words), 0.1)
    size = max(1, int(max_tokens / ratio * 0.95))
    while size > 1:
        pieces = split_words(text, size, size // 8)
        if all(count_tokens(piece) <= max_tokens for piece in pieces):
            return pieces
        size = max(1, int(size * 0.85))
    return split_words(text, 1)


def _fit_table(table: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    lines = table.split("\n")
    if len(lines) < 3:
        return [table]
    header, groups, current = lines[:2], [], []
    for row in lines[2:]:
        candidate = "\n".join(header + current + [row])
        if current and count_tokens(candidate) > max_tokens:
            groups.append("\n".join(header + current))
            current = [row]
        else:
            current.append(row)
    groups.append("\n".join(header + current))
    # Une ligne (ou l'en-tête) trop longue à elle seule : repli sur le découpage texte.
    fitted: list[str] = []
    for group in groups:
        too_long = count_tokens(group) > max_tokens
        fitted.extend(_fit_text(group, count_tokens, max_tokens) if too_long else [group])
    return fitted


def enforce_token_limit(
    chunks: list[Chunk], count_tokens: Callable[[str], int], max_tokens: int
) -> list[Chunk]:
    """Découpe les chunks dont le texte dépasse `max_tokens` ; le parent reste inchangé."""
    if max_tokens <= 0:
        return chunks
    fitted: list[Chunk] = []
    for chunk in chunks:
        if count_tokens(chunk.text) <= max_tokens:
            pieces = [chunk.text]
        elif chunk.chunk_type == "table":
            pieces = _fit_table(chunk.text, count_tokens, max_tokens)
        else:
            pieces = _fit_text(chunk.text, count_tokens, max_tokens)
        for piece in pieces:
            fitted.append(replace(chunk, text=piece, chunk_index=len(fitted)))
    return fitted
