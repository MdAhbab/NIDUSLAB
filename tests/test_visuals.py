"""Comprehensive unit and integration tests for table and figure extraction."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import PROJECT_ROOT, get_settings
from app.contracts import (
    EXPECTED_FIGURE_LABELS,
    EXPECTED_TABLE_LABELS,
    resolve_section_from_label,
)
from app.visuals import (
    extract_all_tables,
    extract_and_render_figures,
    generate_figure_description_via_vlm,
    load_figures,
    load_tables,
    save_figures,
    save_tables,
)

_PRONOUN_RE = re.compile(r"\b(I|we|our|us|my|you|your)\b", re.IGNORECASE)
_CLICHE_RE = re.compile(
    r"\b(furthermore|moreover|needless to say|delve|pivotal|paramount|seamlessly|revolutionize|landscape|game-changer)\b",
    re.IGNORECASE,
)


def test_committed_tables_schema_and_expected_labels() -> None:
    """Verify all 15 tables exist in order with valid Markdown and PNG previews."""
    settings = get_settings()
    tables = load_tables(settings.tables_json_path)

    assert len(tables) == 15
    assert tuple(tbl.label for tbl in tables) == EXPECTED_TABLE_LABELS

    for tbl in tables:
        assert tbl.section == resolve_section_from_label(tbl.label)
        assert 1 <= tbl.page <= 48
        assert tbl.caption
        assert len(tbl.columns) >= 3
        assert len(tbl.rows) >= 2
        assert tbl.raw_grid[0] == tbl.columns
        assert len(tbl.raw_grid) == len(tbl.rows) + 1
        assert tbl.markdown.startswith("| ")
        assert "| --- |" in tbl.markdown
        assert tbl.preview_image.startswith("data/tables/table_")
        assert tbl.preview_image.endswith(".png")

        img_path = (PROJECT_ROOT / tbl.preview_image).resolve()
        assert img_path.exists(), f"Missing table preview: {img_path}"
        with Image.open(img_path) as image:
            width, height = image.size
        assert width >= 300 and height >= 200


def test_table_a_1_1_ground_truth_algorithms_and_scaling() -> None:
    """Verify Table A.1.1 captures all 8 algorithms and exact slow scaling entries."""
    settings = get_settings()
    tables = {tbl.label: tbl for tbl in load_tables(settings.tables_json_path)}
    tbl = tables["Table A.1.1"]

    assert tbl.page == 47
    assert tbl.section == "A.1 Algorithm Selection Guide"
    assert tbl.preview_image == "data/tables/table_A_1_1.png"
    assert tbl.columns == [
        "Algorithm",
        "Interpretability",
        "Needs scaling",
        "Scales to big data",
        "Best suited for",
    ]

    algorithms = [row["Algorithm"] for row in tbl.rows]
    assert algorithms == [
        "Linear / logistic regression",
        "k-nearest neighbours",
        "Naïve Bayes",
        "Decision tree",
        "Random forest",
        "Gradient boosting",
        "Kernel SVM",
        "Neural network",
    ]

    slow_algorithms = {
        row["Algorithm"]
        for row in tbl.rows
        if row["Scales to big data"].lower() == "slow"
    }
    assert slow_algorithms == {"k-nearest neighbours", "Kernel SVM"}

    by_algo = {row["Algorithm"]: row for row in tbl.rows}
    assert "low-dimensional" in by_algo["k-nearest neighbours"]["Best suited for"]
    assert "medium-sized, high-dimensional" in by_algo["Kernel SVM"]["Best suited for"]
    assert "mixed feature types" in by_algo["Decision tree"]["Best suited for"]


def test_table_3_5_1_regularisation_ground_truth() -> None:
    """Verify Table 3.5.1 exact comparison of OLS, Ridge, and Lasso."""
    settings = get_settings()
    tables = {tbl.label: tbl for tbl in load_tables(settings.tables_json_path)}
    tbl = tables["Table 3.5.1"]

    assert tbl.page == 18
    assert tbl.section == "3.5 Regularisation"
    assert tbl.columns == ["Property", "Ordinary least squares", "Ridge", "Lasso"]

    by_prop = {row["Property"]: row for row in tbl.rows}
    zero_row = by_prop["Sets weights exactly to zero"]
    assert zero_row["Ordinary least squares"] == "no"
    assert zero_row["Ridge"] == "no"
    assert zero_row["Lasso"] == "yes"


def test_table_5_3_1_confusion_matrix_and_special_tables() -> None:
    """Verify grouped confusion matrix headers and hyphen/math edge cases."""
    settings = get_settings()
    tables = {tbl.label: tbl for tbl in load_tables(settings.tables_json_path)}

    cm = tables["Table 5.3.1"]
    assert cm.page == 25
    assert cm.columns == ["Actual", "Predicted Positive", "Predicted Negative"]
    assert cm.rows == [
        {
            "Actual": "Positive",
            "Predicted Positive": "True positive (TP)",
            "Predicted Negative": "False negative (FN)",
        },
        {
            "Actual": "Negative",
            "Predicted Positive": "False positive (FP)",
            "Predicted Negative": "True negative (TN)",
        },
    ]

    t121 = tables["Table 1.2.1"]
    assert "Area (m\u00b2)" in t121.columns
    assert len(t121.rows) == 5

    t131 = tables["Table 1.3.1"]
    by_paradigm = {row["Paradigm"]: row for row in t131.rows}
    assert by_paradigm["Reinforcement"]["Typical goal"] == "Maximise long-term reward"
    assert "contrastive learning" in by_paradigm["Self-supervised"]["Example algorithms"]

    t821 = tables["Table 8.2.1"]
    by_act = {row["Name"]: row for row in t821.rows}
    assert by_act["tanh"]["Output range"] == "-1 to 1"

    t931 = tables["Table 9.3.1"]
    by_method = {row["Method"]: row for row in t931.rows}
    assert by_method["Gaussian mixture"]["How it is fitted"] == "expectation-maximisation"
    assert by_method["PCA"]["How it is fitted"] == "eigendecomposition"
    assert by_method["Autoencoder"]["Main choice"] == "size of the bottleneck"


def test_committed_figures_schema_pngs_and_non_overlapping_pages() -> None:
    """Verify all 18 figures exist with 300-DPI PNGs and clean page isolation."""
    settings = get_settings()
    figures = load_figures(settings.figure_descriptions_path)

    assert len(figures) == 18
    assert tuple(fig.label for fig in figures) == EXPECTED_FIGURE_LABELS

    by_label = {fig.label: fig for fig in figures}
    for fig in figures:
        assert fig.section == resolve_section_from_label(fig.label)
        assert 1 <= fig.page <= 48
        assert fig.dpi == 300
        assert fig.caption
        assert len(fig.extracted_labels) >= 3
        assert len(fig.description) >= 200
        assert len(fig.structured_elements) >= 2
        assert fig.image_path.startswith("data/figures/figure_")
        assert fig.image_path.endswith(".png")

        img_path = (PROJECT_ROOT / fig.image_path).resolve()
        assert img_path.exists(), f"Missing figure PNG: {img_path}"
        with Image.open(img_path) as image:
            width, height = image.size
        assert width >= 300 and height >= 300

    # Verify non-overlapping crops on multi-figure pages 27 and 39.
    assert by_label["Figure 5.3.1"].page == 27
    assert by_label["Figure 5.5.1"].page == 27
    assert by_label["Figure 5.3.1"].bbox[3] < by_label["Figure 5.5.1"].bbox[1] - 50.0

    assert by_label["Figure 8.1.1"].page == 39
    assert by_label["Figure 8.2.1"].page == 39
    assert by_label["Figure 8.1.1"].bbox[3] < by_label["Figure 8.2.1"].bbox[1] - 50.0


def test_figure_7_1_1_decision_tree_ground_truth() -> None:
    """Verify Figure 7.1.1 documents exact loan tree nodes, branches, and all 4 paths."""
    settings = get_settings()
    figures = {fig.label: fig for fig in load_figures(settings.figure_descriptions_path)}
    fig = figures["Figure 7.1.1"]

    assert fig.page == 33
    assert fig.section == "7.1 Decision Trees"
    assert fig.image_path == "data/figures/figure_7_1_1.png"

    for token in (
        "Income above 40k",
        "Has guarantor",
        "Debt ratio above 0.45",
        "Approve",
        "Reject",
    ):
        assert token in fig.description

    paths = fig.structured_elements.get("decision_paths", [])
    assert len(paths) == 4
    expected_paths = {
        (("Income above 40k? = no", "Has guarantor? = yes"), "Approve"),
        (("Income above 40k? = no", "Has guarantor? = no"), "Reject"),
        (("Income above 40k? = yes", "Debt ratio above 0.45? = yes"), "Reject"),
        (("Income above 40k? = yes", "Debt ratio above 0.45? = no"), "Approve"),
    }
    observed_paths = {
        (tuple(item["conditions"]), item["outcome"])
        for item in paths
    }
    assert observed_paths == expected_paths


def test_writing_style_no_em_dashes_pronouns_or_cliches() -> None:
    """Enforce zero em-dashes and strict third-person prose across visual outputs."""
    settings = get_settings()

    for artifact_path in (
        settings.tables_json_path,
        settings.figure_descriptions_path,
    ):
        raw_text = artifact_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw_text, f"Found em-dash in {artifact_path}"

    for fig in load_figures(settings.figure_descriptions_path):
        assert "\u2014" not in fig.description
        assert not _PRONOUN_RE.search(fig.description), f"Pronoun found in {fig.label}"
        assert not _CLICHE_RE.search(fig.description), f"Cliche found in {fig.label}"


def test_live_extraction_and_round_trip_serialization(tmp_path: Path) -> None:
    """Verify extraction functions run without API keys and round-trip cleanly."""
    settings = get_settings()
    out_tables_dir = tmp_path / "tables"
    out_figures_dir = tmp_path / "figures"

    tables = extract_all_tables(settings.pdf_path, tables_dir=out_tables_dir, dpi=150)
    assert tuple(tbl.label for tbl in tables) == EXPECTED_TABLE_LABELS
    tables_json = tmp_path / "tables.json"
    save_tables(tables, tables_json)
    reloaded_tables = load_tables(tables_json)
    assert len(reloaded_tables) == 15

    figures = extract_and_render_figures(
        settings.pdf_path,
        figures_dir=out_figures_dir,
        dpi=150,
        existing_descriptions_path=settings.figure_descriptions_path,
    )
    assert tuple(fig.label for fig in figures) == EXPECTED_FIGURE_LABELS
    figures_json = tmp_path / "figures.json"
    save_figures(figures, figures_json)
    reloaded_figures = load_figures(figures_json)
    assert len(reloaded_figures) == 18
    assert any("Debt ratio above 0.45" in f.description for f in reloaded_figures)


def test_generate_figure_description_via_vlm_validation_and_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify VLM helper error handling and style cleanup with a mocked client."""
    settings = get_settings()
    sample_png = (PROJECT_ROOT / "data/figures/figure_7_1_1.png").resolve()

    with pytest.raises(ValueError):
        generate_figure_description_via_vlm(
            sample_png, "Figure 7.1.1", "Caption", [], api_key=""
        )

    with pytest.raises(FileNotFoundError):
        generate_figure_description_via_vlm(
            tmp_path / "missing.png", "Figure 7.1.1", "Caption", [], api_key="test-key"
        )

    class _FakeModels:
        def generate_content(self, model: str, contents: list[object]) -> object:
            return types.SimpleNamespace(
                text="Figure 7.1.1 splits on income\u2014then checks debt ratio."
            )

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = _FakeModels()

    fake_types = types.SimpleNamespace(
        Part=types.SimpleNamespace(from_bytes=lambda data, mime_type: (len(data), mime_type))
    )
    fake_genai = types.SimpleNamespace(Client=_FakeClient, types=fake_types)
    fake_google = types.SimpleNamespace(genai=fake_genai)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    result = generate_figure_description_via_vlm(
        sample_png,
        label="Figure 7.1.1",
        caption="A two-level decision tree for loan approval.",
        extracted_labels=["Income above 40k?", "Approve", "Reject"],
        api_key="dummy-key",
        model=settings.gemini_model,
    )
    assert "\u2014" not in result
    assert "Figure 7.1.1 splits on income, then checks debt ratio." == result
