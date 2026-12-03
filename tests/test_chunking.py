import pytest

from rag.chunking import build_chunks, split_words
from rag.parsing import PageContent, table_to_markdown


def test_split_words_overlap():
    text = " ".join(str(i) for i in range(10))
    pieces = split_words(text, size=4, overlap=1)
    assert pieces[0] == "0 1 2 3"
    assert pieces[1].startswith("3 ")  # 1 mot de recouvrement
    assert pieces[-1].endswith("9")


def test_split_words_invalid_params():
    with pytest.raises(ValueError):
        split_words("a b c", size=2, overlap=2)


def test_split_words_empty():
    assert split_words("   ", size=5) == []


def test_parent_child_structure():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = build_chunks([PageContent(1, text)], child_words=50, overlap=5, parent_words=150)
    assert all(c.chunk_type == "text" for c in chunks)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert all(len(c.parent_text.split()) <= 150 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_table_kept_whole():
    table = table_to_markdown([["Poste", "2023"], ["Résultat", "12"]])
    chunks = build_chunks([PageContent(3, "", [table])])
    assert len(chunks) == 1
    assert chunks[0].chunk_type == "table"
    assert chunks[0].page == 3
    assert "| Résultat | 12 |" in chunks[0].text


def _words(text: str) -> int:
    return len(text.split())


def test_enforce_token_limit_splits_long_text_without_losing_words():
    from rag.chunking import Chunk, enforce_token_limit

    text = " ".join(f"w{i}" for i in range(40))
    chunk = Chunk(text, "parent", 2, 0, "text", "fr", "native")
    result = enforce_token_limit([chunk], _words, max_tokens=10)
    assert len(result) > 1
    assert all(_words(c.text) <= 10 for c in result)
    assert {w for c in result for w in c.text.split()} == set(text.split())
    assert all(c.parent_text == "parent" and c.page == 2 and c.lang == "fr" for c in result)
    assert [c.chunk_index for c in result] == list(range(len(result)))


def test_enforce_token_limit_keeps_short_chunks_untouched():
    from rag.chunking import Chunk, enforce_token_limit

    chunk = Chunk("a b c", "p", 1, 0, "text")
    assert enforce_token_limit([chunk], _words, max_tokens=10) == [chunk]
    assert enforce_token_limit([chunk], _words, max_tokens=0) == [chunk]


def test_enforce_token_limit_splits_tables_by_rows_and_repeats_header():
    from rag.chunking import Chunk, enforce_token_limit

    rows = [["Poste", "2024"]] + [[f"ligne{i}", str(i)] for i in range(12)]
    table = table_to_markdown(rows)
    chunk = Chunk(table, table, 5, 0, "table")
    result = enforce_token_limit([chunk], _words, max_tokens=20)
    assert len(result) > 1
    header = table.split("\n")[0]
    assert all(c.text.split("\n")[0] == header for c in result)
    assert all(_words(c.text) <= 20 for c in result)
    assert {line for c in result for line in c.text.split("\n")[2:]} == set(
        table.split("\n")[2:]
    )
    assert all(c.chunk_type == "table" and c.parent_text == table for c in result)


def test_enforce_token_limit_handles_a_single_table_row_longer_than_the_limit():
    from rag.chunking import Chunk, enforce_token_limit

    long_cell = " ".join(f"x{i}" for i in range(50))
    table = table_to_markdown([["Poste", "2024"], [long_cell, "1"], ["court", "2"]])
    result = enforce_token_limit([Chunk(table, table, 1, 0, "table")], _words, max_tokens=20)
    assert all(_words(c.text) <= 20 for c in result)
    assert "x49" in " ".join(c.text for c in result)
