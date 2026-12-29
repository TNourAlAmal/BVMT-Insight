"""Enveloppe autour de SentenceTransformer (modèle chargé une seule fois)."""


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        from rag.device import model_load_kwargs

        self.model = SentenceTransformer(model_name, **model_load_kwargs())
        self.dim = self.model.get_sentence_embedding_dimension()
        self.max_seq_length = int(getattr(self.model, "max_seq_length", 0) or 0)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vectors.tolist()

    def count_tokens(self, text: str) -> int:
        """Nombre de tokens réels du modèle (repli : nombre de mots)."""
        tokenizer = getattr(self.model, "tokenizer", None)
        if tokenizer is None:
            return len(text.split())
        return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def truncation_stats(self, texts: list[str]) -> tuple[int, int]:
        """(chunks au-dessus de max_seq_length, total) : la fin d'un chunk trop long est ignorée."""
        if not self.max_seq_length:
            return 0, len(texts)
        truncated = sum(1 for t in texts if self.count_tokens(t) > self.max_seq_length)
        return truncated, len(texts)
