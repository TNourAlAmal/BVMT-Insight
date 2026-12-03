import sys
from types import ModuleType

from rag.embeddings import Embedder


def test_embedder_loads_sentence_transformer_lazily(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, show_progress_bar, normalize_embeddings):
            return FakeVectors([[0.1, 0.2] for _ in texts])

    class FakeVectors(list):
        def tolist(self):
            return list(self)

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = Embedder("paraphrase-multilingual-MiniLM-L12-v2")

    assert embedder.dim == 384
    assert embedder.encode(["texte"]) == [[0.1, 0.2]]


def test_truncation_stats_counts_chunks_longer_than_max_seq_length(monkeypatch):
    class FakeTokenizer:
        def __call__(self, text, add_special_tokens, truncation):
            return {"input_ids": list(range(len(text.split())))}

    class FakeSentenceTransformer:
        max_seq_length = 5
        tokenizer = FakeTokenizer()

        def __init__(self, model_name: str):
            pass

        def get_sentence_embedding_dimension(self):
            return 384

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = Embedder("fake")

    assert embedder.max_seq_length == 5
    assert embedder.count_tokens("un deux trois") == 3
    assert embedder.truncation_stats(["a b c", "a b c d e f g", "a"]) == (1, 3)


def test_truncation_stats_without_limit_reports_nothing(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, model_name: str):
            pass

        def get_sentence_embedding_dimension(self):
            return 10

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    assert Embedder("fake").truncation_stats(["a b c"]) == (0, 1)
