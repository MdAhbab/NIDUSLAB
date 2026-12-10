"""Hybrid dense FAISS and lexical BM25 retrieval using Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.chunker import load_chunks, save_chunks
from app.contracts import ChunkRecord, RetrievedChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EXACT_LABEL_BOOST = 0.15
MODALITY_BOOST = 0.008
EXERCISE_SECTION_PENALTY = 0.018

_MODEL_CACHE: dict[str, SentenceTransformer] = {}

_SUPERSCRIPT_MAP = str.maketrans(
    {
        "\u00b2": "^2",
        "\u00b3": "^3",
        "\u00b9": "^1",
        "\u2070": "^0",
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": " ",
    }
)

_SPELLING_ALIASES: dict[str, str] = {
    "neighbours": "neighbors",
    "neighbour": "neighbor",
    "regularisation": "regularization",
    "regularised": "regularized",
    "generalisation": "generalization",
    "generalise": "generalize",
    "optimisation": "optimization",
    "optimise": "optimize",
    "standardisation": "standardization",
    "standardise": "standardize",
    "minimising": "minimizing",
    "minimise": "minimize",
    "minimised": "minimized",
    "maximising": "maximizing",
    "maximise": "maximize",
    "visualisation": "visualization",
    "specialised": "specialized",
    "metres": "meters",
    "metre": "meter",
    "behaviour": "behavior",
    "labelled": "labeled",
    "unlabelled": "unlabeled",
    "modelling": "modeling",
    "normalisation": "normalization",
    "normalise": "normalize",
    "normalised": "normalized",
    "factorisation": "factorization",
}

_LABEL_PHRASE_RE = re.compile(
    r"\b(table|figure|fig\.?)\s+([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)\b"
)

_TOKEN_PATTERN = re.compile(
    r"(?:[a-z]\.\d+(?:\.\d+)*"
    r"|\d+(?:\.\d+)+"
    r"|[a-z0-9]+\^[a-z0-9]+"
    r"|[a-z0-9]+(?:-[a-z0-9]+)+"
    r"|[a-z0-9]+)"
)

_PARSED_LABEL_RE = re.compile(
    r"^\s*(table|figure|fig\.?)\s+([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)\s*$",
    re.IGNORECASE,
)

_TABLE_CUE_RE = re.compile(
    r"\b(?:table|tables|compare|comparison|compared)\b", re.IGNORECASE
)
_FIGURE_CUE_RE = re.compile(
    r"\b(?:figure|figures|fig|tree|plot|plots|diagram|diagrams|curve|curves)\b",
    re.IGNORECASE,
)
_FORMULA_CUE_RE = re.compile(
    r"\b(?:formula|formulas|equation|equations)\b", re.IGNORECASE
)
_EXERCISE_CUE_RE = re.compile(r"\bexercises?\b", re.IGNORECASE)


def _fold_text(text: str) -> str:
    """Normalize superscripts, dashes, diacritics, and letter case."""
    translated = text.translate(_SUPERSCRIPT_MAP)
    decomposed = unicodedata.normalize("NFKD", translated)
    ascii_folded = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return ascii_folded.lower()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize technical machine learning prose, labels, math notation, and hyphenated terms."""
    if not text:
        return []

    folded = _fold_text(text)
    tokens: list[str] = []

    for match in _TOKEN_PATTERN.finditer(folded):
        tok = match.group(0)
        tokens.append(tok)

        if "^" in tok:
            compact = tok.replace("^", "")
            if compact and compact != tok:
                tokens.append(compact)
        elif "-" in tok:
            joined = tok.replace("-", "")
            if joined and joined != tok:
                tokens.append(joined)
            for part in tok.split("-"):
                if not part:
                    continue
                tokens.append(part)
                alias = _SPELLING_ALIASES.get(part)
                if alias:
                    tokens.append(alias)
        else:
            alias = _SPELLING_ALIASES.get(tok)
            if alias:
                tokens.append(alias)

    for match in _LABEL_PHRASE_RE.finditer(folded):
        raw_kind = match.group(1).rstrip(".")
        kind = "figure" if raw_kind == "fig" else raw_kind
        code = match.group(2)
        tokens.append(f"{kind} {code}")

    return tokens


def _load_sentence_transformer(model_name: str) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model, preferring local files first."""
    cached = _MODEL_CACHE.get(model_name)
    if cached is not None:
        return cached
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def _query_matches_chunk_label(query_folded: str, chunk_label: str) -> bool:
    """Check whether a query explicitly names a table or figure label."""
    label_folded = _fold_text(chunk_label).strip().rstrip(".")
    if not label_folded:
        return False

    parsed = _PARSED_LABEL_RE.match(label_folded)
    if parsed:
        raw_kind = parsed.group(1).rstrip(".")
        kind = "figure" if raw_kind == "fig" else raw_kind
        code = parsed.group(2)
        code_esc = re.escape(code)

        if kind == "table":
            if re.search(rf"\btable\s+{code_esc}(?![a-z0-9]|\.\d)", query_folded):
                return True
            conflicting = {
                "figure",
                "fig",
                "definition",
                "equation",
                "eq",
                "section",
                "chapter",
            }
        else:
            if re.search(
                rf"\b(?:figure|fig\.?)\s+{code_esc}(?![a-z0-9]|\.\d)", query_folded
            ):
                return True
            conflicting = {
                "table",
                "definition",
                "equation",
                "eq",
                "section",
                "chapter",
            }

        for match in re.finditer(
            rf"(?<![a-z0-9.]){code_esc}(?![a-z0-9]|\.\d)", query_folded
        ):
            prefix_slice = query_folded[: match.start()]
            prev_match = re.search(r"([a-z]+\.?)\s+$", prefix_slice)
            prev_word = prev_match.group(1).rstrip(".") if prev_match else ""
            if prev_word not in conflicting:
                return True
        return False

    return bool(
        re.search(rf"(?<![a-z0-9]){re.escape(label_folded)}(?![a-z0-9])", query_folded)
    )


class HybridRetriever:
    """Hybrid dense vector and lexical BM25 retriever fused via Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
    ) -> None:
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self._model: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._bm25: BM25Okapi | None = None
        self._chunks: list[ChunkRecord] = []

    @property
    def chunks(self) -> list[ChunkRecord]:
        """Return a shallow copy of the indexed ChunkRecord list."""
        return list(self._chunks)

    @property
    def is_ready(self) -> bool:
        """Report whether dense and lexical indexes are populated."""
        return (
            self._index is not None
            and self._bm25 is not None
            and len(self._chunks) > 0
        )

    def _get_model(self) -> SentenceTransformer:
        """Return the active SentenceTransformer model, loading it lazily."""
        if self._model is None:
            self._model = _load_sentence_transformer(self.embedding_model)
        return self._model

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode strings into L2-normalized contiguous float32 embeddings."""
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        faiss.normalize_L2(matrix)
        return matrix

    def _build_bm25(self, chunks: list[ChunkRecord]) -> BM25Okapi:
        """Construct a BM25Okapi lexical index over tokenized chunk texts."""
        tokenized_corpus: list[list[str]] = []
        for chunk in chunks:
            toks = tokenize_for_bm25(chunk.text)
            tokenized_corpus.append(toks if toks else ["empty"])
        return BM25Okapi(tokenized_corpus)

    def build(self, chunks: list[ChunkRecord]) -> None:
        """Build dense FAISS and lexical BM25 indexes from ChunkRecord items."""
        if not chunks:
            raise ValueError("Cannot build HybridRetriever index from an empty chunk list.")

        validated = [ChunkRecord.model_validate(c) for c in chunks]
        embeddings = self._encode_texts([chunk.text for chunk in validated])
        dim = int(embeddings.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        bm25 = self._build_bm25(validated)

        self._chunks = validated
        self._index = index
        self._bm25 = bm25

    def save(self, index_dir: Path) -> None:
        """Persist FAISS binary index, chunk JSON, and index metadata to disk."""
        if not self.is_ready or self._index is None:
            raise RuntimeError("HybridRetriever index is not built or loaded.")

        target_dir = Path(index_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target_dir / "chunks.faiss"))
        save_chunks(self._chunks, target_dir / "chunks.json")

        meta: dict[str, Any] = {
            "embedding_model": self.embedding_model,
            "rrf_k": self.rrf_k,
            "chunk_count": len(self._chunks),
            "embedding_dim": int(self._index.d),
        }
        (target_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, index_dir: Path) -> None:
        """Reload persisted FAISS index and chunks, then rebuild BM25 in memory."""
        source_dir = Path(index_dir)
        faiss_path = source_dir / "chunks.faiss"
        chunks_path = source_dir / "chunks.json"
        meta_path = source_dir / "meta.json"

        for required_path in (faiss_path, chunks_path, meta_path):
            if not required_path.exists():
                raise FileNotFoundError(f"Missing retrieval index artifact: {required_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        loaded_model = str(meta.get("embedding_model", self.embedding_model))
        if loaded_model != self.embedding_model:
            self.embedding_model = loaded_model
            self._model = None
        if "rrf_k" in meta:
            self.rrf_k = int(meta["rrf_k"])

        loaded_chunks = load_chunks(chunks_path)
        loaded_index = faiss.read_index(str(faiss_path))

        if loaded_index.ntotal != len(loaded_chunks):
            raise ValueError(
                f"FAISS vector count ({loaded_index.ntotal}) does not match chunk count ({len(loaded_chunks)})."
            )
        if not loaded_chunks:
            raise ValueError("Loaded retrieval index contains zero chunks.")

        self._chunks = loaded_chunks
        self._index = loaded_index
        self._bm25 = self._build_bm25(loaded_chunks)

    def search(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        """Run hybrid FAISS and BM25 retrieval fused via Reciprocal Rank Fusion."""
        if not self.is_ready or self._index is None or self._bm25 is None:
            raise RuntimeError("HybridRetriever index is not built or loaded.")

        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0:
            return []

        total_chunks = len(self._chunks)
        candidate_k = min(total_chunks, max(top_k * 4, 24))

        query_vec = self._encode_texts([f"{BGE_QUERY_PREFIX}{cleaned_query}"])
        dense_scores_arr, dense_indices_arr = self._index.search(query_vec, candidate_k)

        dense_ranks: dict[int, int] = {}
        dense_scores: dict[int, float] = {}
        for rank_pos, (idx_raw, score_raw) in enumerate(
            zip(dense_indices_arr[0], dense_scores_arr[0]), start=1
        ):
            idx = int(idx_raw)
            if idx < 0 or idx >= total_chunks:
                continue
            dense_ranks[idx] = rank_pos
            dense_scores[idx] = float(score_raw)

        query_tokens = tokenize_for_bm25(cleaned_query)
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}
        if query_tokens:
            raw_bm25 = self._bm25.get_scores(query_tokens)
            scored_indices = [
                (idx, float(raw_bm25[idx]))
                for idx in range(total_chunks)
                if float(raw_bm25[idx]) > 0.0
            ]
            scored_indices.sort(key=lambda item: (-item[1], item[0]))
            for rank_pos, (idx, score_val) in enumerate(
                scored_indices[:candidate_k], start=1
            ):
                bm25_ranks[idx] = rank_pos
                bm25_scores[idx] = score_val

        query_folded = _fold_text(cleaned_query)
        boost_table = bool(_TABLE_CUE_RE.search(query_folded))
        boost_figure = bool(_FIGURE_CUE_RE.search(query_folded))
        boost_formula = bool(_FORMULA_CUE_RE.search(query_folded))
        wants_exercises = bool(_EXERCISE_CUE_RE.search(query_folded))

        exact_label_hits: set[int] = set()
        for idx, chunk in enumerate(self._chunks):
            if chunk.label and _query_matches_chunk_label(query_folded, chunk.label):
                exact_label_hits.add(idx)

        candidate_indices = (
            set(dense_ranks.keys()) | set(bm25_ranks.keys()) | exact_label_hits
        )

        ranked_results: list[tuple[tuple[float, float, float, int], RetrievedChunk]] = []
        for idx in candidate_indices:
            chunk = self._chunks[idx]
            d_rank = dense_ranks.get(idx)
            b_rank = bm25_ranks.get(idx)
            d_score = dense_scores.get(idx, 0.0)
            b_score = bm25_scores.get(idx, 0.0)

            rrf_score = 0.0
            if d_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + d_rank)
            if b_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + b_rank)

            if idx in exact_label_hits:
                rrf_score += EXACT_LABEL_BOOST

            if chunk.type == "table" and boost_table:
                rrf_score += MODALITY_BOOST
            elif chunk.type == "figure" and boost_figure:
                rrf_score += MODALITY_BOOST
            elif chunk.type == "formula" and boost_formula:
                rrf_score += MODALITY_BOOST

            if not wants_exercises and "exercises" in chunk.section.lower():
                rrf_score = max(0.0, rrf_score - EXERCISE_SECTION_PENALTY)

            retrieved = RetrievedChunk(
                chunk=chunk,
                dense_rank=d_rank,
                bm25_rank=b_rank,
                dense_score=d_score,
                bm25_score=b_score,
                rrf_score=rrf_score,
            )
            sort_key = (-rrf_score, -d_score, -b_score, idx)
            ranked_results.append((sort_key, retrieved))

        ranked_results.sort(key=lambda item: item[0])
        return [item[1] for item in ranked_results[: min(top_k, total_chunks)]]
