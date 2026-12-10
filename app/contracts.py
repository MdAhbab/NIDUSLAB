"""Shared data schemas, canonical section mappings, and text style utilities."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ChunkType = Literal["text", "table", "figure", "formula"]
TextBlockKind = Literal[
    "paragraph",
    "definition",
    "key_idea",
    "worked_example",
    "formula",
    "exercise",
    "list",
    "frontmatter",
]

CANONICAL_SECTIONS: dict[str, str] = {
    "1.1": "1.1 Defining Machine Learning",
    "1.2": "1.2 Data, Features and Targets",
    "1.3": "1.3 Types of Learning",
    "1.4": "1.4 Learning and Generalisation",
    "1.5": "1.5 The Machine Learning Workflow",
    "1.6": "1.6 Parameters and Hyperparameters",
    "2.1": "2.1 Representing Data",
    "2.2": "2.2 Probability and Uncertainty",
    "2.3": "2.3 Optimisation",
    "3.1": "3.1 The Linear Model",
    "3.2": "3.2 Fitting by Least Squares",
    "3.3": "3.3 Flexibility, Underfitting and Overfitting",
    "3.4": "3.4 The Bias-Variance Trade-off",
    "3.5": "3.5 Regularisation",
    "3.6": "3.6 Measuring Regression Quality",
    "4.1": "4.1 Logistic Regression",
    "4.2": "4.2 Training a Classifier",
    "4.3": "4.3 More Than Two Classes",
    "4.4": "4.4 Generative and Discriminative Approaches",
    "5.1": "5.1 Splitting the Data",
    "5.2": "5.2 Cross-Validation",
    "5.3": "5.3 Measuring Classification Performance",
    "5.4": "5.4 Choosing Hyperparameters",
    "5.5": "5.5 Diagnosing Problems",
    "6.1": "6.1 k-Nearest Neighbours",
    "6.2": "6.2 Naïve Bayes",
    "7.1": "7.1 Decision Trees",
    "7.2": "7.2 Ensemble Methods",
    "7.3": "7.3 Support Vector Machines",
    "8.1": "8.1 From Neurons to Networks",
    "8.2": "8.2 Activation Functions",
    "8.3": "8.3 How Networks Learn",
    "8.4": "8.4 Training Networks Well",
    "8.5": "8.5 Specialised Architectures",
    "9.1": "9.1 Clustering",
    "9.2": "9.2 Gaussian Mixture Models",
    "9.3": "9.3 Dimensionality Reduction",
    "A.1": "A.1 Algorithm Selection Guide",
    "A.2": "A.2 Project Checklist",
    "A.3": "A.3 Responsible Machine Learning",
    "A.4": "A.4 Further Reading",
}

CANONICAL_CHAPTERS: dict[str, str] = {
    "1": "Chapter 1: What Is Machine Learning?",
    "2": "Chapter 2: Foundations: Data, Probability and Optimisation",
    "3": "Chapter 3: Linear Models for Regression",
    "4": "Chapter 4: Linear Models for Classification",
    "5": "Chapter 5: Model Evaluation and Selection",
    "6": "Chapter 6: Nearest Neighbours and Naïve Bayes",
    "7": "Chapter 7: Trees, Ensembles and Support Vector Machines",
    "8": "Chapter 8: Neural Networks",
    "9": "Chapter 9: Unsupervised Learning",
    "A": "Appendix A: Practical Guide and Further Reading",
}

EXPECTED_TABLE_LABELS: tuple[str, ...] = (
    "Table 1.2.1",
    "Table 1.3.1",
    "Table 2.3.1",
    "Table 3.5.1",
    "Table 4.4.1",
    "Table 5.3.1",
    "Table 5.3.2",
    "Table 5.5.1",
    "Table 6.1.1",
    "Table 6.2.1",
    "Table 7.2.1",
    "Table 7.3.1",
    "Table 8.2.1",
    "Table 9.3.1",
    "Table A.1.1",
)

EXPECTED_FIGURE_LABELS: tuple[str, ...] = (
    "Figure 1.5.1",
    "Figure 2.2.1",
    "Figure 2.3.1",
    "Figure 3.2.1",
    "Figure 3.3.1",
    "Figure 3.4.1",
    "Figure 4.1.1",
    "Figure 5.2.1",
    "Figure 5.3.1",
    "Figure 5.5.1",
    "Figure 6.1.1",
    "Figure 7.1.1",
    "Figure 7.1.2",
    "Figure 7.3.1",
    "Figure 8.1.1",
    "Figure 8.2.1",
    "Figure 9.1.1",
    "Figure 9.3.1",
)


def normalize_section_title(raw_section: str) -> str:
    """Normalize a raw PDF section heading into its canonical section string."""
    cleaned = re.sub(r"\s+", " ", raw_section.replace("\u2013", "-").replace("\u2014", "-")).strip()
    match = re.match(r"^([1-9A]\.\d+)\b", cleaned)
    if match:
        prefix = match.group(1)
        if prefix in CANONICAL_SECTIONS:
            return CANONICAL_SECTIONS[prefix]
    return cleaned


def resolve_section_from_label(label: str, fallback: str = "") -> str:
    """Resolve the canonical section title from a table or figure label."""
    match = re.search(r"([1-9A]\.\d+)\.\d+", label)
    if match:
        prefix = match.group(1)
        if prefix in CANONICAL_SECTIONS:
            return CANONICAL_SECTIONS[prefix]
    return normalize_section_title(fallback) if fallback else fallback


def enforce_writing_style(text: str) -> str:
    """Remove em-dashes and normalize punctuation for objective technical prose."""
    if not text:
        return ""
    cleaned = text.replace("\u2014", ", ").replace(" -- ", ", ")
    cleaned = cleaned.replace("\u2013", "-")
    cleaned = re.sub(r",\s*,", ",", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class SourceItem(BaseModel):
    """Citation entry returned inside POST /ask responses."""

    model_config = ConfigDict(extra="forbid")

    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=48)
    type: ChunkType
    label: str = ""


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    model_config = ConfigDict(extra="forbid")

    question: str

    @field_validator("question")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must contain non-whitespace characters.")
        if len(cleaned) > 2000:
            raise ValueError("Question exceeds maximum length of 2000 characters.")
        return cleaned


class AskResponse(BaseModel):
    """Exact response payload required for POST /ask."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceItem]


class FormulaBlock(BaseModel):
    """Structured mathematical formula extracted from a single PDF page."""

    equation_id: str = ""
    expression: str
    context: str
    section: str
    page: int = Field(..., ge=1, le=48)


class WorkedExampleBlock(BaseModel):
    """Complete worked numerical example kept intact on its originating page."""

    title: str
    body: str
    formula_hint: str = ""
    section: str
    page: int = Field(..., ge=1, le=48)


class TextBlock(BaseModel):
    """Clean prose, callout, or formula block extracted from a PDF page."""

    block_kind: TextBlockKind
    heading: str = ""
    text: str
    section: str
    page: int = Field(..., ge=1, le=48)
    bbox: list[float] = Field(default_factory=list)


class PageExtractionRecord(BaseModel):
    """Page-level audit record saved to data/extracted_pages.json."""

    page: int = Field(..., ge=1, le=48)
    printed_page: str = ""
    chapter: str = ""
    sections_on_page: list[str] = Field(default_factory=list)
    active_section_start: str = ""
    clean_text: str = ""
    blocks: list[TextBlock] = Field(default_factory=list)
    formulas: list[FormulaBlock] = Field(default_factory=list)
    worked_examples: list[WorkedExampleBlock] = Field(default_factory=list)
    table_labels: list[str] = Field(default_factory=list)
    figure_labels: list[str] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)


class TableRecord(BaseModel):
    """Structured table extracted from Machine_Learning_Essentials.pdf."""

    label: str
    caption: str
    section: str
    page: int = Field(..., ge=1, le=48)
    columns: list[str]
    rows: list[dict[str, str]]
    raw_grid: list[list[str]]
    markdown: str
    preview_image: str = ""
    bbox: list[float] = Field(default_factory=list)


class FigureRecord(BaseModel):
    """Vector-drawn figure crop and verified factual text description."""

    label: str
    caption: str
    section: str
    page: int = Field(..., ge=1, le=48)
    image_path: str
    dpi: int = 300
    bbox: list[float] = Field(default_factory=list)
    extracted_labels: list[str] = Field(default_factory=list)
    description: str
    structured_elements: dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    """Structure-aware retrieval chunk with validated citation metadata."""

    chunk_id: str
    text: str
    section: str
    page: int = Field(..., ge=1, le=48)
    type: ChunkType
    label: str = ""
    token_count: int = Field(..., ge=1)
    char_count: int = Field(..., ge=1)
    preview_asset: str = ""

    def to_source_item(self) -> SourceItem:
        """Convert chunk metadata into an API SourceItem."""
        return SourceItem(
            section=self.section,
            page=self.page,
            type=self.type,
            label=self.label,
        )


class RetrievedChunk(BaseModel):
    """Single chunk returned by hybrid dense and BM25 Reciprocal Rank Fusion."""

    chunk: ChunkRecord
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0


class MathComputation(BaseModel):
    """Deterministic Python AST evaluation trace for numerical questions."""

    is_calculation: bool = False
    formula_name: str = ""
    formula_display: str = ""
    expression_evaluated: str = ""
    parameters: dict[str, float] = Field(default_factory=dict)
    numeric_result: float | None = None
    formatted_result: str = ""
    steps: list[str] = Field(default_factory=list)
    source_page: int | None = None
    source_section: str = ""
    source_type: ChunkType = "text"
    source_label: str = ""


class SynthesisMetrics(BaseModel):
    """Latency, provider, and token telemetry for response headers and logs."""

    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    used_math_engine: bool = False


class SynthesisResult(BaseModel):
    """Internal synthesis envelope keeping AskResponse separate from metrics."""

    response: AskResponse
    metrics: SynthesisMetrics
    math_detail: MathComputation | None = None
