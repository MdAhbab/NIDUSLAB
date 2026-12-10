"""Unit and integration tests for app.extractor and data/extracted_pages.json."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.contracts import (
    CANONICAL_SECTIONS,
    EXPECTED_FIGURE_LABELS,
    EXPECTED_TABLE_LABELS,
    PageExtractionRecord,
)
from app.extractor import (
    _join_wrapped_lines,
    _normalize_text,
    extract_all_pages,
    load_extracted_pages,
    save_extracted_pages,
)

SETTINGS = get_settings()
PDF_PATH = SETTINGS.pdf_path
EXTRACTED_JSON_PATH = SETTINGS.extracted_pages_path


@pytest.fixture(scope="module")
def extracted_records() -> list[PageExtractionRecord]:
    """Load extracted page records generated from Machine_Learning_Essentials.pdf."""
    assert EXTRACTED_JSON_PATH.exists(), (
        f"Expected {EXTRACTED_JSON_PATH} to exist before running extractor tests."
    )
    return load_extracted_pages(EXTRACTED_JSON_PATH)


def test_missing_pdf_raises_file_not_found(tmp_path: Path) -> None:
    """Verify extract_all_pages raises FileNotFoundError for a missing file."""
    missing = tmp_path / "missing_book.pdf"
    with pytest.raises(FileNotFoundError):
        extract_all_pages(missing)


def test_corrupt_or_directory_pdf_raises_runtime_error(tmp_path: Path) -> None:
    """Verify extract_all_pages raises RuntimeError for directories or corrupt PDF files."""
    with pytest.raises(RuntimeError):
        extract_all_pages(tmp_path)

    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf document")
    with pytest.raises(RuntimeError):
        extract_all_pages(bad_pdf)


def test_load_extracted_pages_missing_file_raises(tmp_path: Path) -> None:
    """Verify load_extracted_pages raises FileNotFoundError when JSON path is absent."""
    with pytest.raises(FileNotFoundError):
        load_extracted_pages(tmp_path / "missing.json")


def test_save_and_load_round_trip(
    extracted_records: list[PageExtractionRecord],
    tmp_path: Path,
) -> None:
    """Verify save_extracted_pages and load_extracted_pages preserve all 48 records."""
    target = tmp_path / "roundtrip.json"
    save_extracted_pages(extracted_records, target)
    reloaded = load_extracted_pages(target)
    assert len(reloaded) == 48
    assert [r.model_dump() for r in reloaded] == [r.model_dump() for r in extracted_records]


def test_normalize_text_and_dehyphenation_helpers() -> None:
    """Verify Unicode minus, superscript, em-dash, and hyphenated line-break normalization."""
    sample = "A 100 m\u00b2 house has R\u00b2 = 0.95 \u2014 slope \u22121.5 and e-z decay."
    normalized = _normalize_text(sample)
    assert "\u2014" not in normalized
    assert "\u2212" not in normalized
    assert "100 m^2" in normalized
    assert "R^2" in normalized
    assert "-1.5" in normalized
    assert "e^(-z)" in normalized

    assert _join_wrapped_lines(["reinforce-", "ment learning"]) == "reinforcement learning"
    assert _join_wrapped_lines(["dimension-", "ality reduction"]) == "dimensionality reduction"
    assert _join_wrapped_lines(["gradient-", "descent step"]) == "gradient-descent step"
    assert _join_wrapped_lines(["two-", "dimensional Gaussian"]) == "two-dimensional Gaussian"


def test_exact_48_pages_and_printed_page_offsets(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify exact 1..48 PDF page numbering and printed-page offsets."""
    assert len(extracted_records) == 48
    assert [r.page for r in extracted_records] == list(range(1, 49))

    expected_printed = {
        1: "",
        2: "ii",
        3: "iii",
        4: "iv",
        5: "1",
        16: "12",
        18: "14",
        33: "29",
        47: "43",
        48: "44",
    }
    for pdf_page, printed in expected_printed.items():
        assert extracted_records[pdf_page - 1].printed_page == printed

    # Verify every page between 5 and 48 follows the exact -4 printed page offset.
    for pdf_page in range(5, 49):
        assert extracted_records[pdf_page - 1].printed_page == str(pdf_page - 4)


def test_pdfplumber_cross_check_recorded_on_every_page(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify pdfplumber cross-check notes exist on all 48 pages and fix cover title spacing."""
    for record in extracted_records:
        assert any("pdfplumber cross-check verified:" in note for note in record.extraction_notes), (
            f"Missing pdfplumber verification note on page {record.page}."
        )
    assert "Machine Learning" in extracted_records[0].clean_text
    assert "MachineLearning" not in extracted_records[0].clean_text


def test_chapter_section_hierarchy_and_continuity(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify front matter, split heading merge on p.29, exercises, and section continuity."""
    assert extracted_records[0].active_section_start == "Front Matter"
    assert extracted_records[1].active_section_start == "Preface"
    assert extracted_records[2].active_section_start == "Contents"
    assert extracted_records[3].active_section_start == "Contents"

    # Verify split same-line heading "6.1" + "k-Nearest Neighbours" on page 29.
    assert "6.1 k-Nearest Neighbours" in extracted_records[28].sections_on_page

    # Verify continuous mid-section inheritance across page breaks.
    assert extracted_records[5].active_section_start == "1.2 Data, Features and Targets"
    assert extracted_records[15].active_section_start == "3.2 Fitting by Least Squares"
    assert extracted_records[17].active_section_start == "3.5 Regularisation"
    assert extracted_records[25].active_section_start == "5.3 Measuring Classification Performance"
    assert extracted_records[26].active_section_start == "5.4 Choosing Hyperparameters"
    assert extracted_records[47].active_section_start == "A.2 Project Checklist"

    # Verify all 9 chapter exercise sections and all canonical numbered sections are present.
    all_sections = {sec for r in extracted_records for sec in r.sections_on_page}
    for ch_num in range(1, 10):
        assert f"{ch_num}. Exercises" in all_sections
    for canonical in CANONICAL_SECTIONS.values():
        assert canonical in all_sections, f"Canonical section missing: {canonical}"


def test_table_and_figure_labels_and_interior_exclusions(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify all 15 tables and 18 figures are indexed and their interior text is excluded."""
    all_tables = tuple(label for r in extracted_records for label in r.table_labels)
    all_figures = tuple(label for r in extracted_records for label in r.figure_labels)
    assert all_tables == EXPECTED_TABLE_LABELS
    assert all_figures == EXPECTED_FIGURE_LABELS

    # Verify two-figure pages p.27 and p.39 both detect both figures cleanly.
    assert extracted_records[26].figure_labels == ["Figure 5.3.1", "Figure 5.5.1"]
    assert extracted_records[38].figure_labels == ["Figure 8.1.1", "Figure 8.2.1"]

    # Verify interior table cells and figure labels never leak into prose blocks.
    forbidden_interior_tokens = [
        "Define problem",
        "Collect & clean data",
        "Bivariate Gaussian",
        "False positive rate",
        "True positive rate",
        "Income above 40k?",
        "Has guarantor?",
        "Hidden 1",
        "Hidden 2",
        "Degree 1 (underfit)",
        "Scree plot (8",
        "Cost per step",
        "Penalty on weights",
        "What fraction is correct?",
        "Settings to tune",
        "Best suited for",
    ]
    for record in extracted_records:
        for block in record.blocks:
            for token in forbidden_interior_tokens:
                assert token not in block.text, (
                    f"Interior table or figure token '{token}' leaked on page {record.page}."
                )


def test_all_ten_worked_examples_intact_including_page_16(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify all 10 worked examples are atomic and verify page 16 house-price parameters."""
    all_examples = [we for r in extracted_records for we in r.worked_examples]
    assert len(all_examples) == 10

    we_blocks = [
        b for r in extracted_records for b in r.blocks if b.block_kind == "worked_example"
    ]
    assert len(we_blocks) == 10

    p16 = extracted_records[15]
    assert len(p16.worked_examples) == 1
    p16_we = p16.worked_examples[0]
    assert p16_we.page == 16
    assert p16_we.section == "3.2 Fitting by Least Squares"
    assert p16_we.title == "Worked Example: Reading a fitted model"
    for expected_token in ("40", "2.1", "-1.5", "100 m^2", "20", "220", "235", "+15"):
        assert expected_token in p16_we.body, f"Missing '{expected_token}' in p.16 worked example."

    p16_we_text_blocks = [b for b in p16.blocks if b.block_kind == "worked_example"]
    assert len(p16_we_text_blocks) == 1
    assert p16_we_text_blocks[0].section == "3.2 Fitting by Least Squares"
    assert "40 + 210 - 30 = 220" in p16_we_text_blocks[0].text


def test_definitions_and_key_ideas_preserved(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify Definition X.Y.Z and Key Idea callouts remain atomic with proper block kinds."""
    definitions = [b for r in extracted_records for b in r.blocks if b.block_kind == "definition"]
    key_ideas = [b for r in extracted_records for b in r.blocks if b.block_kind == "key_idea"]

    assert len(definitions) >= 45
    assert len(key_ideas) == 5

    # Verify Definition 2.2.1 on p.11 and Definition 2.3.2 on p.13 include their equations intact.
    p11_defs = [b for b in extracted_records[10].blocks if b.block_kind == "definition"]
    assert len(p11_defs) == 1
    assert "(2.2.1)" in p11_defs[0].text

    p13_defs = [b for b in extracted_records[12].blocks if b.block_kind == "definition"]
    assert len(p13_defs) == 1
    assert "(2.3.1)" in p13_defs[0].text


def test_all_four_numbered_equations_and_key_inline_formulas(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify all 4 numbered display equations and required named inline formulas."""
    numbered = {
        f.equation_id: f
        for r in extracted_records
        for f in r.formulas
        if f.equation_id
    }
    assert set(numbered.keys()) == {"2.2.1", "2.3.1", "3.1.1", "4.1.1"}

    assert numbered["2.2.1"].page == 11
    assert numbered["2.2.1"].section == "2.2 Probability and Uncertainty"
    assert "P(hypothesis | evidence)" in numbered["2.2.1"].expression
    assert "/ P(evidence)" in numbered["2.2.1"].expression

    assert numbered["2.3.1"].page == 13
    assert numbered["2.3.1"].section == "2.3 Optimisation"
    assert numbered["2.3.1"].expression == "new weights = old weights - learning rate × gradient"

    assert numbered["3.1.1"].page == 15
    assert numbered["3.1.1"].section == "3.1 The Linear Model"
    assert numbered["3.1.1"].expression == "predicted value = intercept + weight × feature"

    assert numbered["4.1.1"].page == 20
    assert numbered["4.1.1"].section == "4.1 Logistic Regression"
    assert numbered["4.1.1"].expression == "sigmoid(z) = 1 / (1 + e^(-z))"

    all_formula_blocks = [
        b for r in extracted_records for b in r.blocks if b.block_kind == "formula"
    ]
    all_formulas = [f for r in extracted_records for f in r.formulas]
    assert len(all_formula_blocks) == len(all_formulas)

    formula_headings = {b.heading for b in all_formula_blocks}
    required_formula_markers = (
        "Mean squared error (MSE)",
        "Root mean squared error (RMSE)",
        "Mean absolute error (MAE)",
        "Coefficient of determination (R^2)",
        "Ridge regression penalty",
        "Lasso regression penalty",
        "Feature standardisation",
        "Odds and log-odds",
        "Softmax function",
        "Precision",
        "Recall (sensitivity)",
        "F1 score",
        "Specificity",
        "Euclidean distance",
        "Manhattan distance",
        "Cosine distance",
        "Entropy",
        "Gini impurity (Gini index)",
        "Information gain",
        "ReLU activation function",
        "Tanh activation function",
    )
    for marker in required_formula_markers:
        assert any(marker in heading for heading in formula_headings), (
            f"Expected inline formula block for '{marker}'."
        )


def test_zero_running_headers_footers_and_zero_em_dashes(
    extracted_records: list[PageExtractionRecord],
) -> None:
    """Verify zero running headers/footers leak into body text and zero em-dashes exist in JSON."""
    raw_json = EXTRACTED_JSON_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_json
    assert "\u2212" not in raw_json

    running_header_fragments = (
        "CHAPTER 1 WHAT IS MACHINE LEARNING?",
        "CHAPTER 2 FOUNDATIONS: DATA, PROBABILITY AND OPTIMISATION",
        "CHAPTER 3 LINEAR MODELS FOR REGRESSION",
        "CHAPTER 4 LINEAR MODELS FOR CLASSIFICATION",
        "CHAPTER 5 MODEL EVALUATION AND SELECTION",
        "CHAPTER 6 NEAREST NEIGHBOURS AND NAÏVE BAYES",
        "CHAPTER 7 TREES, ENSEMBLES AND SUPPORT VECTOR MACHINES",
        "CHAPTER 8 NEURAL NETWORKS",
        "CHAPTER 9 UNSUPERVISED LEARNING",
        "CHAPTER A PRACTICAL GUIDE AND FURTHER READING",
        "1.4 LEARNING AND GENERALISATION",
        "3.6 MEASURING REGRESSION QUALITY",
        "5.3 MEASURING CLASSIFICATION PERFORMANCE",
        "9.3 DIMENSIONALITY REDUCTION",
    )
    for record in extracted_records:
        for fragment in running_header_fragments:
            assert fragment not in record.clean_text, (
                f"Running header '{fragment}' leaked into clean_text on page {record.page}."
            )
            for block in record.blocks:
                assert fragment not in block.text, (
                    f"Running header '{fragment}' leaked into block on page {record.page}."
                )
        # Verify standalone printed page footer never appears as a body block.
        if record.printed_page:
            for block in record.blocks:
                assert block.text.strip() != record.printed_page


def test_direct_extract_all_pages_matches_saved_artifact() -> None:
    """Verify live extraction from Machine_Learning_Essentials.pdf matches saved JSON artifact."""
    live_records = extract_all_pages(PDF_PATH)
    saved_records = load_extracted_pages(EXTRACTED_JSON_PATH)
    assert len(live_records) == 48
    assert [r.model_dump() for r in live_records] == [r.model_dump() for r in saved_records]
