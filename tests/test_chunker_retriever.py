"""Unit and integration tests for structure-aware chunking and hybrid retrieval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.chunker import (
    CHUNKING_RATIONALE,
    PROSE_MAX_CHARS,
    PROSE_OVERLAP_CHARS,
    PROSE_TARGET_CHARS,
    build_chunks,
    load_chunks,
    save_chunks,
)
from app.contracts import (
    ChunkRecord,
    FigureRecord,
    FormulaBlock,
    PageExtractionRecord,
    TableRecord,
    TextBlock,
    WorkedExampleBlock,
)
from app.retriever import (
    BGE_QUERY_PREFIX,
    EXACT_LABEL_BOOST,
    HybridRetriever,
    MODALITY_BOOST,
    tokenize_for_bm25,
)


def _make_realistic_corpus() -> (
    tuple[list[PageExtractionRecord], list[TableRecord], list[FigureRecord]]
):
    """Build realistic textbook fixtures covering all chunk types and edge cases."""
    long_prose_3_3 = (
        "Basis functions are fixed transformations of the original features added as new columns so that a linear model describes curved relationships. "
        "The model remains linear in its weights, so least squares fits it in the exact same manner. "
        "Polynomial regression applies linear regression to powers of a single input feature, including its square and cube. "
        "The highest power used is the polynomial degree, which governs how many bends the fitted curve may display. "
        "A low-degree curve lacks flexibility and underfits systematic curvature in the underlying signal. "
        "Underfitting occurs when a model is too simple to capture the real pattern in the training observations. "
        "It performs poorly on the training set and equally poorly on unseen validation records. "
        "Increasing polynomial degree adds capacity so the fitted line follows complex fluctuations more closely. "
        "When degree becomes excessive, the curve passes near every noisy sample and oscillates wildly between samples. "
        "Balancing flexibility against sample size requires evaluating error on held-out validation data. "
        "Cross-validation splits the dataset into folds to estimate out-of-sample error reliably across candidate degrees."
    )

    pages = [
        PageExtractionRecord(
            page=2,
            printed_page="ii",
            chapter="Preface",
            sections_on_page=["Preface"],
            active_section_start="Preface",
            blocks=[
                TextBlock(
                    block_kind="frontmatter",
                    heading="Preface",
                    text=(
                        "Machine learning builds programs whose behaviour is shaped by data rather than explicit rules. "
                        "This book explains core algorithms\u2014what each method does, why it works, and when it fails."
                    ),
                    section="Preface",
                    page=2,
                )
            ],
        ),
        PageExtractionRecord(
            page=3,
            printed_page="iii",
            chapter="Contents",
            sections_on_page=["Contents"],
            active_section_start="Contents",
            blocks=[
                TextBlock(
                    block_kind="frontmatter",
                    heading="Contents",
                    text=(
                        "1.1 Defining Machine Learning . . . . . . . . . 1\n"
                        "3.5 Regularisation . . . . . . . . . 14\n"
                        "7.1 Decision Trees . . . . . . . . . 29\n"
                        "A.1 Algorithm Selection Guide . . . . . . . . . 43"
                    ),
                    section="Contents",
                    page=3,
                )
            ],
        ),
        PageExtractionRecord(
            page=5,
            printed_page="1",
            chapter="Chapter 1: What Is Machine Learning?",
            sections_on_page=[
                "1.1 Defining Machine Learning",
                "1.2 Data, Features and Targets",
            ],
            active_section_start="1.1 Defining Machine Learning",
            blocks=[
                TextBlock(
                    block_kind="definition",
                    heading="Definition 1.1.1 (Machine learning)",
                    text=(
                        "Definition 1.1.1 (Machine learning). Machine learning is the field of computer science "
                        "concerned with algorithms that improve performance on a task by learning from data rather "
                        "than following rules written explicitly by a programmer."
                    ),
                    section="1.1 Defining Machine Learning",
                    page=5,
                ),
                TextBlock(
                    block_kind="paragraph",
                    heading="Model",
                    text=(
                        "A model is the learned function, rule set, or structure produced by a learning algorithm "
                        "that maps a new feature vector to a prediction or decision."
                    ),
                    section="1.1 Defining Machine Learning",
                    page=5,
                ),
                TextBlock(
                    block_kind="paragraph",
                    heading="Dataset",
                    text=(
                        "A dataset is an organised collection of records called examples, each describing one "
                        "object or event in a consistent tabular format with features and an optional target."
                    ),
                    section="1.2 Data, Features and Targets",
                    page=5,
                ),
            ],
        ),
        PageExtractionRecord(
            page=13,
            printed_page="9",
            chapter="Chapter 2: Foundations: Data, Probability and Optimisation",
            sections_on_page=["2.3 Optimisation"],
            active_section_start="2.3 Optimisation",
            blocks=[
                TextBlock(
                    block_kind="definition",
                    heading="Definition 2.3.2 (Gradient descent)",
                    text=(
                        "Gradient descent is the iterative method of minimising an objective by repeatedly taking "
                        "a small step in the direction opposite to the gradient."
                    ),
                    section="2.3 Optimisation",
                    page=13,
                ),
                TextBlock(
                    block_kind="formula",
                    heading="Equation (2.3.1)",
                    text="new weights = old weights - learning rate * gradient (2.3.1)",
                    section="2.3 Optimisation",
                    page=13,
                ),
            ],
            formulas=[
                FormulaBlock(
                    equation_id="(2.3.1)",
                    expression="new weights = old weights - learning rate * gradient",
                    context=(
                        "Gradient descent updates model weights iteratively opposite to the gradient. "
                        "The learning rate hyperparameter sets the size of each update step."
                    ),
                    section="2.3 Optimisation",
                    page=13,
                )
            ],
        ),
        PageExtractionRecord(
            page=16,
            printed_page="12",
            chapter="Chapter 3: Linear Models for Regression",
            sections_on_page=[
                "3.2 Fitting by Least Squares",
                "3.3 Flexibility, Underfitting and Overfitting",
            ],
            active_section_start="3.2 Fitting by Least Squares",
            blocks=[
                TextBlock(
                    block_kind="worked_example",
                    heading="Worked Example: Reading a fitted model",
                    text=(
                        "A model for house prices (in thousands of dollars) is fitted on area and age. "
                        "It learns an intercept of 40, a weight of 2.1 on area in square metres, and a weight of -1.5 on age in years. "
                        "A 100 m^2 house aged 20 years is predicted at 40 + 210 - 30 = 220 thousand dollars. "
                        "Each extra square metre adds $2100 to the prediction; each additional year of age subtracts $1500. "
                        "If the house sold for 235, the residual is +15."
                    ),
                    section="3.2 Fitting by Least Squares",
                    page=16,
                ),
                TextBlock(
                    block_kind="paragraph",
                    heading="",
                    text=long_prose_3_3,
                    section="3.3 Flexibility, Underfitting and Overfitting",
                    page=16,
                ),
                TextBlock(
                    block_kind="definition",
                    heading="Definition 3.3.1 (Overfitting)",
                    text=(
                        "Definition 3.3.1 (Overfitting). A model overfits when it learns the noise and accidental "
                        "quirks of its training sample along with the real pattern. It performs very well on "
                        "training data but noticeably worse on new data."
                    ),
                    section="3.3 Flexibility, Underfitting and Overfitting",
                    page=16,
                ),
            ],
            worked_examples=[
                WorkedExampleBlock(
                    title="Worked Example: Reading a fitted model",
                    body=(
                        "A model for house prices (in thousands of dollars) is fitted on area and age. "
                        "It learns an intercept of 40, a weight of 2.1 on area in square metres, and a weight of -1.5 on age in years. "
                        "A 100 m^2 house aged 20 years is therefore predicted at 40 + 210 - 30 = 220 thousand dollars. "
                        "Each extra square metre adds about $2100 to the prediction; each additional year of age subtracts about $1500. "
                        "If the house actually sold for 235, the residual is +15."
                    ),
                    formula_hint="predicted_price = 40 + 2.1 * area_m2 - 1.5 * age_years",
                    section="3.2 Fitting by Least Squares",
                    page=16,
                )
            ],
        ),
        PageExtractionRecord(
            page=18,
            printed_page="14",
            chapter="Chapter 3: Linear Models for Regression",
            sections_on_page=["3.5 Regularisation", "3.6 Measuring Regression Quality"],
            active_section_start="3.5 Regularisation",
            blocks=[
                TextBlock(
                    block_kind="paragraph",
                    heading="Ridge and Lasso regression",
                    text=(
                        "Ridge regression adds an L2 penalty proportional to the sum of squared weights, shrinking weights smoothly towards zero without setting them exactly to zero. "
                        "Lasso regression adds an L1 penalty proportional to the sum of absolute weights and drives many weights to exactly zero for automatic feature selection."
                    ),
                    section="3.5 Regularisation",
                    page=18,
                ),
                TextBlock(
                    block_kind="key_idea",
                    heading="Key Idea",
                    text=(
                        "Always standardise features before applying ridge or lasso. "
                        "Otherwise the penalty falls unequally on features merely because of the units in which they are recorded."
                    ),
                    section="3.5 Regularisation",
                    page=18,
                ),
                TextBlock(
                    block_kind="paragraph",
                    heading="RMSE and MAE",
                    text=(
                        "Root mean squared error (RMSE) is the square root of MSE and is sensitive to large errors. "
                        "Mean absolute error (MAE) averages residual magnitudes and is less affected by extreme outliers."
                    ),
                    section="3.6 Measuring Regression Quality",
                    page=18,
                ),
            ],
        ),
        PageExtractionRecord(
            page=20,
            printed_page="16",
            chapter="Chapter 4: Linear Models for Classification",
            sections_on_page=["4.1 Logistic Regression"],
            active_section_start="4.1 Logistic Regression",
            blocks=[
                TextBlock(
                    block_kind="paragraph",
                    heading="Log-odds",
                    text=(
                        "Logistic regression maps a linear score through the sigmoid function to obtain a class probability between zero and one."
                    ),
                    section="4.1 Logistic Regression",
                    page=20,
                )
            ],
            formulas=[
                FormulaBlock(
                    equation_id="(4.1.1)",
                    expression="sigma(z) = 1 / (1 + exp(-z))",
                    context="Sigmoid link function mapping log-odds z to class probability between 0 and 1.",
                    section="4.1 Logistic Regression",
                    page=20,
                )
            ],
        ),
        PageExtractionRecord(
            page=33,
            printed_page="29",
            chapter="Chapter 7: Trees, Ensembles and Support Vector Machines",
            sections_on_page=["7.1 Decision Trees"],
            active_section_start="7.1 Decision Trees",
            blocks=[
                TextBlock(
                    block_kind="definition",
                    heading="Definition 7.1.1 (Decision tree)",
                    text=(
                        "Definition 7.1.1 (Decision tree). A decision tree is a model that makes predictions by "
                        "asking a sequence of simple yes/no questions about the features, each answer leading to "
                        "the next question until a leaf prediction is reached."
                    ),
                    section="7.1 Decision Trees",
                    page=33,
                ),
                TextBlock(
                    block_kind="paragraph",
                    heading="Impurity",
                    text=(
                        "Impurity measures how mixed the classes are within a group of examples. "
                        "Entropy and the Gini index are the two most common impurity criteria for tree splits."
                    ),
                    section="7.1 Decision Trees",
                    page=33,
                ),
            ],
        ),
        PageExtractionRecord(
            page=47,
            printed_page="43",
            chapter="Appendix A: Practical Guide and Further Reading",
            sections_on_page=["A.1 Algorithm Selection Guide", "A.2 Project Checklist"],
            active_section_start="A.1 Algorithm Selection Guide",
            blocks=[
                TextBlock(
                    block_kind="paragraph",
                    heading="Baseline",
                    text=(
                        "A baseline is the simplest reasonable model for a task, such as predicting the average value "
                        "or most common class, giving later models a clear reference point."
                    ),
                    section="A.2 Project Checklist",
                    page=47,
                )
            ],
        ),
    ]

    table_3_5_1 = TableRecord(
        label="Table 3.5.1",
        caption="Ordinary, ridge and lasso regression compared.",
        section="3.5 Regularisation",
        page=18,
        columns=["Property", "Ordinary least squares", "Ridge", "Lasso"],
        rows=[
            {
                "Property": "Penalty on weights",
                "Ordinary least squares": "none",
                "Ridge": "sum of squares",
                "Lasso": "sum of absolute values",
            },
            {
                "Property": "Direct formula available",
                "Ordinary least squares": "yes",
                "Ridge": "yes",
                "Lasso": "no",
            },
            {
                "Property": "Sets weights exactly to zero",
                "Ordinary least squares": "no",
                "Ridge": "no",
                "Lasso": "yes",
            },
            {
                "Property": "Handles correlated features",
                "Ordinary least squares": "poorly",
                "Ridge": "well",
                "Lasso": "keeps one, drops others",
            },
            {
                "Property": "Main benefit",
                "Ordinary least squares": "simplicity",
                "Ridge": "stability",
                "Lasso": "feature selection",
            },
        ],
        raw_grid=[],
        markdown=(
            "| Property | Ordinary least squares | Ridge | Lasso |\n"
            "| --- | --- | --- | --- |\n"
            "| Penalty on weights | none | sum of squares | sum of absolute values |\n"
            "| Direct formula available | yes | yes | no |\n"
            "| Sets weights exactly to zero | no | no | yes |\n"
            "| Handles correlated features | poorly | well | keeps one, drops others |\n"
            "| Main benefit | simplicity | stability | feature selection |"
        ),
        preview_image="data/tables/table_3_5_1.png",
    )

    table_a_1_1 = TableRecord(
        label="Table A.1.1",
        caption="A practical guide to the algorithms in this book.",
        section="A.1 Algorithm Selection Guide",
        page=47,
        columns=[
            "Algorithm",
            "Interpretability",
            "Needs scaling",
            "Scales to big data",
            "Best suited for",
        ],
        rows=[
            {
                "Algorithm": "Linear / logistic regression",
                "Interpretability": "high",
                "Needs scaling": "yes",
                "Scales to big data": "yes",
                "Best suited for": "baselines, explanation, many sparse features",
            },
            {
                "Algorithm": "k-nearest neighbours",
                "Interpretability": "medium",
                "Needs scaling": "yes",
                "Scales to big data": "slow",
                "Best suited for": "small, low-dimensional data",
            },
            {
                "Algorithm": "Na\u00efve Bayes",
                "Interpretability": "medium",
                "Needs scaling": "no",
                "Scales to big data": "yes",
                "Best suited for": "text classification",
            },
            {
                "Algorithm": "Decision tree",
                "Interpretability": "high",
                "Needs scaling": "no",
                "Scales to big data": "yes",
                "Best suited for": "readable rules, mixed feature types",
            },
            {
                "Algorithm": "Random forest",
                "Interpretability": "medium",
                "Needs scaling": "no",
                "Scales to big data": "yes",
                "Best suited for": "robust default for tables",
            },
            {
                "Algorithm": "Gradient boosting",
                "Interpretability": "low",
                "Needs scaling": "no",
                "Scales to big data": "yes",
                "Best suited for": "highest accuracy on tables",
            },
            {
                "Algorithm": "Kernel SVM",
                "Interpretability": "low",
                "Needs scaling": "yes",
                "Scales to big data": "slow",
                "Best suited for": "medium-sized, high-dimensional data",
            },
            {
                "Algorithm": "Neural network",
                "Interpretability": "low",
                "Needs scaling": "yes",
                "Scales to big data": "yes",
                "Best suited for": "images, audio, text, very large data",
            },
        ],
        raw_grid=[],
        markdown=(
            "| Algorithm | Interpretability | Needs scaling | Scales to big data | Best suited for |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Linear / logistic regression | high | yes | yes | baselines, explanation, many sparse features |\n"
            "| k-nearest neighbours | medium | yes | slow | small, low-dimensional data |\n"
            "| Na\u00efve Bayes | medium | no | yes | text classification |\n"
            "| Decision tree | high | no | yes | readable rules, mixed feature types |\n"
            "| Random forest | medium | no | yes | robust default for tables |\n"
            "| Gradient boosting | low | no | yes | highest accuracy on tables |\n"
            "| Kernel SVM | low | yes | slow | medium-sized, high-dimensional data |\n"
            "| Neural network | low | yes | yes | images, audio, text, very large data |"
        ),
        preview_image="data/tables/table_a_1_1.png",
    )

    figure_7_1_1 = FigureRecord(
        label="Figure 7.1.1",
        caption="A two-level decision tree for loan approval. Every path from the root to a leaf is a readable rule.",
        section="7.1 Decision Trees",
        page=33,
        image_path="data/figures/figure_7_1_1.png",
        extracted_labels=[
            "Income above 40k?",
            "Debt ratio above 0.45?",
            "Has guarantor?",
            "Approve",
            "Reject",
            "Loan approval flowchart",
        ],
        description=(
            "A two-level binary decision tree for loan approval. "
            "The root node tests 'Income above 40k?'. "
            "If yes, the right branch tests 'Debt ratio above 0.45?': if yes (for example debt ratio 0.5), the leaf predicts Reject; if no, the leaf predicts Approve. "
            "If no, the left branch tests 'Has guarantor?': if yes, the leaf predicts Approve; if no, the leaf predicts Reject."
        ),
    )

    return pages, [table_3_5_1, table_a_1_1], [figure_7_1_1]


@pytest.fixture(scope="module")
def built_chunks() -> list[ChunkRecord]:
    """Build chunks once from the shared realistic fixture corpus."""
    pages, tables, figures = _make_realistic_corpus()
    return build_chunks(pages, tables, figures)


@pytest.fixture(scope="module")
def built_retriever(built_chunks: list[ChunkRecord]) -> HybridRetriever:
    """Build a HybridRetriever once over the shared realistic corpus."""
    retriever = HybridRetriever(embedding_model="BAAI/bge-small-en-v1.5", rrf_k=60)
    retriever.build(built_chunks)
    return retriever


def test_chunking_constants_and_rationale() -> None:
    """Verify exported sizing constants and objective third-person rationale."""
    assert PROSE_TARGET_CHARS == 600
    assert PROSE_MAX_CHARS == 950
    assert PROSE_OVERLAP_CHARS == 120
    assert "\u2014" not in CHUNKING_RATIONALE
    assert "600" in CHUNKING_RATIONALE
    assert "950" in CHUNKING_RATIONALE
    assert "120" in CHUNKING_RATIONALE
    assert "atomic" in CHUNKING_RATIONALE.lower()
    lower_words = set(CHUNKING_RATIONALE.lower().split())
    assert not (lower_words & {"i", "we", "our", "us", "my", "you", "your"})


def test_atomic_integrity_for_table_figure_formula_and_worked_example(
    built_chunks: list[ChunkRecord],
) -> None:
    """Ensure tables, figures, formulas, and worked examples are never split or duplicated."""
    table_chunks = [c for c in built_chunks if c.type == "table"]
    assert [c.label for c in table_chunks] == ["Table 3.5.1", "Table A.1.1"]

    table_a = next(c for c in table_chunks if c.label == "Table A.1.1")
    assert table_a.char_count > 1200
    assert table_a.page == 47
    assert table_a.section == "A.1 Algorithm Selection Guide"
    assert table_a.preview_asset == "data/tables/table_a_1_1.png"
    assert "Section: A.1 Algorithm Selection Guide | Table A.1.1:" in table_a.text
    assert "| Algorithm | Interpretability |" in table_a.text
    assert "Row k-nearest neighbours: Interpretability = medium; Needs scaling = yes; Scales to big data = slow;" in table_a.text
    assert "Row Kernel SVM: Interpretability = low; Needs scaling = yes; Scales to big data = slow;" in table_a.text

    figure_chunks = [c for c in built_chunks if c.type == "figure"]
    assert len(figure_chunks) == 1
    fig_711 = figure_chunks[0]
    assert fig_711.label == "Figure 7.1.1"
    assert fig_711.page == 33
    assert fig_711.section == "7.1 Decision Trees"
    assert fig_711.preview_asset == "data/figures/figure_7_1_1.png"
    assert "Income above 40k?" in fig_711.text
    assert "Debt ratio above 0.45?" in fig_711.text
    assert "Loan approval flowchart" in fig_711.text

    formula_chunks = [c for c in built_chunks if c.type == "formula"]
    assert len(formula_chunks) == 2
    eq_231 = [c for c in formula_chunks if "(2.3.1)" in c.text]
    assert len(eq_231) == 1
    assert eq_231[0].label == ""
    assert eq_231[0].page == 13
    assert "new weights = old weights - learning rate * gradient" in eq_231[0].text

    worked_example_chunks = [
        c for c in built_chunks if "Worked Example: Reading a fitted model" in c.text
    ]
    assert len(worked_example_chunks) == 1
    we_chunk = worked_example_chunks[0]
    assert we_chunk.type == "text"
    assert we_chunk.label == ""
    assert we_chunk.page == 16
    assert we_chunk.section == "3.2 Fitting by Least Squares"
    assert "intercept of 40" in we_chunk.text
    assert "residual is +15" in we_chunk.text
    assert "predicted_price = 40 + 2.1 * area_m2 - 1.5 * age_years" in we_chunk.text


def test_oversized_worked_example_figure_and_formula_never_split() -> None:
    """Confirm oversized worked examples, figures, and formulas stay in single atomic chunks."""
    long_body = " ".join(
        [
            f"Step {i}: Evaluate linear prediction 40 + 2.1 * {50 + i} - 1.5 * {i} and record the residual."
            for i in range(1, 25)
        ]
    )
    long_fig_desc = " ".join(
        [
            f"Branch {i}: Node splits feature x_{i} at threshold {i * 0.1:.1f} and routes samples to leaf {i}."
            for i in range(1, 25)
        ]
    )
    long_formula_ctx = " ".join(
        [
            f"Term w_{i} multiplies standardized input x_{i} in the regularized linear objective."
            for i in range(1, 25)
        ]
    )
    assert len(long_body) > 1200
    assert len(long_fig_desc) > 1200
    assert len(long_formula_ctx) > 1200

    page = PageExtractionRecord(
        page=16,
        active_section_start="3.2 Fitting by Least Squares",
        worked_examples=[
            WorkedExampleBlock(
                title="Worked Example: Extended regression walkthrough",
                body=long_body,
                section="3.2 Fitting by Least Squares",
                page=16,
            )
        ],
        formulas=[
            FormulaBlock(
                equation_id="(3.5.1)",
                expression="J(w) = MSE(w) + lambda * sum(w_j^2)",
                context=long_formula_ctx,
                section="3.5 Regularisation",
                page=16,
            )
        ],
    )
    figure = FigureRecord(
        label="Figure 7.1.2",
        caption="Extended impurity curve across split thresholds.",
        section="7.1 Decision Trees",
        page=33,
        image_path="data/figures/figure_7_1_2.png",
        description=long_fig_desc,
    )
    chunks = build_chunks([page], [], [figure])
    assert len(chunks) == 3

    we_chunk = next(c for c in chunks if c.type == "text")
    assert we_chunk.label == ""
    assert we_chunk.char_count > 1200
    assert "Step 1:" in we_chunk.text and "Step 24:" in we_chunk.text

    formula_chunk = next(c for c in chunks if c.type == "formula")
    assert formula_chunk.label == ""
    assert formula_chunk.char_count > 1200
    assert "Term w_1 " in formula_chunk.text and "Term w_24 " in formula_chunk.text

    fig_chunk = next(c for c in chunks if c.type == "figure")
    assert fig_chunk.label == "Figure 7.1.2"
    assert fig_chunk.char_count > 1200
    assert "Branch 1:" in fig_chunk.text and "Branch 24:" in fig_chunk.text


def test_cross_page_same_section_and_fallback_extracts() -> None:
    """Verify same-section pages never merge and block-only or raw_grid fallbacks work."""
    p16 = PageExtractionRecord(
        page=16,
        active_section_start="3.3 Flexibility, Underfitting and Overfitting",
        blocks=[
            TextBlock(
                block_kind="paragraph",
                text="Page sixteen explains polynomial degree and low-capacity bias clearly.",
                section="3.3 Flexibility, Underfitting and Overfitting",
                page=16,
            ),
            TextBlock(
                block_kind="worked_example",
                heading="Block-only Worked Example",
                text="Compute prediction 10 + 3 * 4 = 22 directly from linear coefficients.",
                section="3.3 Flexibility, Underfitting and Overfitting",
                page=16,
            ),
        ],
    )
    p17 = PageExtractionRecord(
        page=17,
        active_section_start="3.3 Flexibility, Underfitting and Overfitting",
        blocks=[
            TextBlock(
                block_kind="paragraph",
                text="Page seventeen continues section 3.3 with variance and noisy sample swings.",
                section="3.3 Flexibility, Underfitting and Overfitting",
                page=17,
            ),
            TextBlock(
                block_kind="formula",
                heading="MSE Formula",
                text="MSE = (1 / n) * sum((y_i - y_hat_i)^2)",
                section="3.3 Flexibility, Underfitting and Overfitting",
                page=17,
            ),
        ],
    )
    raw_grid_table = TableRecord(
        label="Table 1.3.1",
        caption="Supervised versus unsupervised learning.",
        section="1.3 Types of Learning",
        page=6,
        columns=[],
        rows=[],
        raw_grid=[
            ["Paradigm", "Targets", "Typical task"],
            ["Supervised", "labelled", "classification and regression"],
            ["Unsupervised", "unlabelled", "clustering and PCA"],
        ],
        markdown="",
        preview_image="data/tables/table_1_3_1.png",
    )

    chunks = build_chunks([p16, p17], [raw_grid_table], [])
    p16_prose = [c for c in chunks if c.page == 16 and "Page sixteen" in c.text]
    p17_prose = [c for c in chunks if c.page == 17 and "Page seventeen" in c.text]
    assert len(p16_prose) == 1
    assert len(p17_prose) == 1
    assert "Page seventeen" not in p16_prose[0].text
    assert "Page sixteen" not in p17_prose[0].text

    block_we = [c for c in chunks if "Block-only Worked Example" in c.text]
    assert len(block_we) == 1 and block_we[0].type == "text"

    block_formula = [c for c in chunks if "MSE Formula" in c.text]
    assert len(block_formula) == 1 and block_formula[0].type == "formula"

    table_chunk = next(c for c in chunks if c.type == "table")
    assert table_chunk.label == "Table 1.3.1"
    assert "| Paradigm | Targets | Typical task |" in table_chunk.text
    assert "Row Supervised: Targets = labelled; Typical task = classification and regression." in table_chunk.text


def test_single_page_section_invariance_and_prose_overlap(
    built_chunks: list[ChunkRecord],
) -> None:
    """Verify prose never merges across pages or sections and overlap stays local."""
    toc_chunks = [c for c in built_chunks if c.page == 3]
    assert toc_chunks == []

    p5_chunks = [c for c in built_chunks if c.page == 5]
    p5_sections = [c.section for c in p5_chunks]
    assert "1.1 Defining Machine Learning" in p5_sections
    assert "1.2 Data, Features and Targets" in p5_sections
    for chunk in p5_chunks:
        if chunk.section == "1.1 Defining Machine Learning":
            assert "organised collection of records" not in chunk.text
        if chunk.section == "1.2 Data, Features and Targets":
            assert "Definition 1.1.1" not in chunk.text

    p16_sec_33_chunks = [
        c
        for c in built_chunks
        if c.page == 16 and c.section == "3.3 Flexibility, Underfitting and Overfitting"
    ]
    assert len(p16_sec_33_chunks) >= 2
    for chunk in p16_sec_33_chunks:
        assert chunk.char_count <= PROSE_MAX_CHARS

    first_body = p16_sec_33_chunks[0].text.split("\n", 1)[1]
    second_body = p16_sec_33_chunks[1].text.split("\n", 1)[1]
    shared_prefix = second_body.split("\n\n", 1)[0]
    assert len(shared_prefix) > 20
    assert len(shared_prefix) <= PROSE_OVERLAP_CHARS
    assert first_body.endswith(shared_prefix)

    def_chunks = [
        c for c in p16_sec_33_chunks if "Definition 3.3.1 (Overfitting)" in c.text
    ]
    assert len(def_chunks) == 1
    assert "noticeably worse on new data." in def_chunks[0].text

    p18_sec_35 = [
        c for c in built_chunks if c.page == 18 and c.section == "3.5 Regularisation" and c.type == "text"
    ]
    p18_sec_36 = [
        c for c in built_chunks if c.page == 18 and c.section == "3.6 Measuring Regression Quality"
    ]
    assert len(p18_sec_35) >= 1
    assert len(p18_sec_36) == 1
    assert "Key Idea" in " ".join(c.text for c in p18_sec_35)
    assert "RMSE" not in " ".join(c.text for c in p18_sec_35)
    assert "Key Idea" not in p18_sec_36[0].text


def test_chunk_metadata_schema_and_style_rules(
    built_chunks: list[ChunkRecord], tmp_path: Path
) -> None:
    """Validate Pydantic contracts, unique IDs, em-dash removal, and JSON round-trip."""
    chunk_ids = [c.chunk_id for c in built_chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    for chunk in built_chunks:
        assert 1 <= chunk.page <= 48
        assert chunk.section.strip() != ""
        assert chunk.type in {"text", "table", "figure", "formula"}
        assert chunk.token_count >= 1
        assert chunk.char_count == len(chunk.text)
        assert "\u2014" not in chunk.text
        assert "\u2014" not in chunk.section
        assert "\u2014" not in chunk.label
        assert chunk.text.startswith(f"[{chunk.section} | PDF p.{chunk.page}")
        if chunk.type in {"table", "figure"}:
            assert chunk.label != ""
        else:
            assert chunk.label == ""
        source_item = chunk.to_source_item()
        assert source_item.section == chunk.section
        assert source_item.page == chunk.page
        assert source_item.type == chunk.type
        assert source_item.label == chunk.label

    out_path = tmp_path / "chunks.json"
    save_chunks(built_chunks, out_path)
    reloaded = load_chunks(out_path)
    assert reloaded == built_chunks


def test_bm25_tokenizer_preserves_domain_tokens() -> None:
    """Confirm domain-aware BM25 tokenization keeps labels, hyphens, math, and decimals."""
    tokens_label = tokenize_for_bm25("Compare Table A.1.1 and Figure 7.1.1 with 3.5.1 and 4.1.1.")
    assert "table a.1.1" in tokens_label
    assert "a.1.1" in tokens_label
    assert "figure 7.1.1" in tokens_label
    assert "7.1.1" in tokens_label
    assert "3.5.1" in tokens_label
    assert "4.1.1" in tokens_label

    tokens_ml = tokenize_for_bm25(
        "Use k-NN, k-nearest neighbours, cross-validation, log-odds, L1, L2, and Na\u00efve Bayes."
    )
    assert "k-nn" in tokens_ml
    assert "knn" in tokens_ml
    assert "k-nearest" in tokens_ml
    assert "nearest" in tokens_ml
    assert "cross-validation" in tokens_ml
    assert "log-odds" in tokens_ml
    assert "k" in tokens_ml
    assert "l1" in tokens_ml
    assert "l2" in tokens_ml
    assert "naive" in tokens_ml
    assert "neighbors" in tokens_ml

    tokens_math = tokenize_for_bm25(
        "House-price 70 m^2 and 100 m\u00b2, R\u00b2 = 0.85, income 40k, debt ratio 0.45 vs 0.5."
    )
    assert "m^2" in tokens_math
    assert "m2" in tokens_math
    assert "r^2" in tokens_math
    assert "r2" in tokens_math
    assert "40k" in tokens_math
    assert "0.45" in tokens_math
    assert "0.5" in tokens_math


def test_hybrid_rrf_retrieval_benchmarks(built_retriever: HybridRetriever) -> None:
    """Verify hybrid retrieval accuracy across all core benchmark query types."""
    assert built_retriever.is_ready
    assert len(built_retriever.chunks) > 0
    assert BGE_QUERY_PREFIX.startswith("Represent this sentence")

    res_exact = built_retriever.search("Summarize Table A.1.1.", top_k=5)
    assert res_exact[0].chunk.type == "table"
    assert res_exact[0].chunk.label == "Table A.1.1"
    assert res_exact[0].rrf_score >= EXACT_LABEL_BOOST

    res_bare = built_retriever.search("Explain 7.1.1.", top_k=5)
    assert res_bare[0].chunk.type == "figure"
    assert res_bare[0].chunk.label == "Figure 7.1.1"
    assert res_bare[0].rrf_score >= EXACT_LABEL_BOOST

    res_def = built_retriever.search("What is Definition 7.1.1?", top_k=5)
    assert res_def[0].chunk.type == "text"
    assert "Definition 7.1.1" in res_def[0].chunk.text

    res_semantic = built_retriever.search(
        "Which algorithms are slow to scale to big data?", top_k=5
    )
    assert res_semantic[0].chunk.type == "table"
    assert res_semantic[0].chunk.label == "Table A.1.1"

    res_figure = built_retriever.search(
        "Loan tree: income above 40k, debt ratio 0.5", top_k=5
    )
    assert res_figure[0].chunk.type == "figure"
    assert res_figure[0].chunk.label == "Figure 7.1.1"
    assert res_figure[0].chunk.page == 33

    res_worked = built_retriever.search(
        "House-price model: 70 m^2, 5 years old", top_k=5
    )
    assert res_worked[0].chunk.page == 16
    assert "Worked Example: Reading a fitted model" in res_worked[0].chunk.text

    res_false_premise = built_retriever.search(
        "Does ridge regression set weights to exactly zero?", top_k=5
    )
    top_two_sections = {r.chunk.section for r in res_false_premise[:2]}
    top_two_labels = {r.chunk.label for r in res_false_premise[:2]}
    assert "3.5 Regularisation" in top_two_sections
    assert "Table 3.5.1" in top_two_labels

    res_formula = built_retriever.search(
        "What is the gradient descent update formula?", top_k=5
    )
    assert res_formula[0].chunk.type == "formula"
    assert res_formula[0].chunk.page == 13
    assert res_formula[0].rrf_score > MODALITY_BOOST


def test_retriever_save_load_persistence_and_error_guards(
    built_retriever: HybridRetriever, tmp_path: Path
) -> None:
    """Confirm FAISS and chunk persistence round-trip and defensive error checks."""
    index_dir = tmp_path / "hybrid index"
    built_retriever.save(index_dir)

    assert (index_dir / "chunks.faiss").exists()
    assert (index_dir / "chunks.json").exists()
    assert (index_dir / "meta.json").exists()

    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert meta["rrf_k"] == 60
    assert meta["chunk_count"] == len(built_retriever.chunks)

    reloaded = HybridRetriever()
    assert not reloaded.is_ready
    with pytest.raises(RuntimeError):
        reloaded.search("Table A.1.1")
    with pytest.raises(RuntimeError):
        reloaded.save(tmp_path / "empty_save")
    with pytest.raises(ValueError):
        reloaded.build([])
    with pytest.raises(FileNotFoundError):
        reloaded.load(tmp_path / "missing_dir")

    reloaded.load(index_dir)
    assert reloaded.is_ready
    assert reloaded.chunks == built_retriever.chunks
    assert reloaded.search("   ", top_k=5) == []

    for query in [
        "Table A.1.1",
        "slow to scale to big data",
        "Loan tree: income above 40k, debt ratio 0.5",
        "House-price model: 70 m^2, 5 years old",
        "Does ridge regression set weights to exactly zero?",
    ]:
        orig_res = built_retriever.search(query, top_k=5)
        load_res = reloaded.search(query, top_k=5)
        assert [r.chunk.chunk_id for r in load_res] == [r.chunk.chunk_id for r in orig_res]
        for orig_item, load_item in zip(orig_res, load_res):
            assert load_item.rrf_score == pytest.approx(orig_item.rrf_score, rel=1e-6)


def test_real_extracted_data_when_available() -> None:
    """Run an end-to-end chunking smoke check when real data JSON artifacts exist."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    pages_path = data_dir / "extracted_pages.json"
    tables_path = data_dir / "tables.json"
    figures_path = data_dir / "figure_descriptions.json"

    if not (pages_path.exists() and tables_path.exists() and figures_path.exists()):
        pytest.skip("Extracted JSON artifacts from Subagents 1 and 2 are not yet present.")

    pages = [
        PageExtractionRecord.model_validate(item)
        for item in json.loads(pages_path.read_text(encoding="utf-8"))
    ]
    tables = [
        TableRecord.model_validate(item)
        for item in json.loads(tables_path.read_text(encoding="utf-8"))
    ]
    figures = [
        FigureRecord.model_validate(item)
        for item in json.loads(figures_path.read_text(encoding="utf-8"))
    ]

    chunks = build_chunks(pages, tables, figures)
    assert len(chunks) > 0
    assert sum(1 for c in chunks if c.type == "table") == len(tables)
    assert sum(1 for c in chunks if c.type == "figure") == len(figures)
    for chunk in chunks:
        assert "\u2014" not in chunk.text
        chunk.to_source_item()
