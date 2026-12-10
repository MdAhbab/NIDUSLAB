# Test and Evaluation Report

This report records automated unit tests, live verification gate checks, the 24-question live benchmark against `Machine_Learning_Essentials.pdf`, and three engineering defects identified during testing.

## Test Configuration

- **Reference corpus**: `Machine_Learning_Essentials.pdf` (48 pages, 15 tables, 18 figures, 29 formulas, 10 worked examples, 228 indexed chunks).
- **Automated suite**: `python -m pytest tests/ -v` covering extraction, visuals, chunking, hybrid retrieval, AST math evaluation, grounding, FastAPI validation, and persisted index integration.
- **Live HTTP benchmark**: `python scripts/evaluate_benchmark.py --base-url http://127.0.0.1:8000` executed against `uvicorn app.main:app` running offline on local CPU (`LLM_PROVIDER=local_hf`, model `Qwen/Qwen2.5-1.5B-Instruct`, zero cloud API cost).
- **Raw benchmark log**: `data/benchmark_results.json`.

## Core Four Verification Gate Results (Live `POST /ask`)

| Case | Question | Live Answer Summary | Returned Source | Status |
| :--- | :--- | :--- | :--- | :--- |
| Table (`TB1`) | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM (`Scales to big data = slow`). | `A.1 Algorithm Selection Guide`, p.47, `table`, `Table A.1.1` | PASS |
| Figure (`F1`) | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject (`Income above 40k? -> yes`, `Debt ratio above 0.45?` with `0.5 > 0.45 -> yes -> Reject`). | `7.1 Decision Trees`, p.33, `figure`, `Figure 7.1.1` | PASS |
| Calculation (`C1`) | House-price model: 70 m^2, 5 years old. Price? | `$179,500` (`179.5` thousand dollars) via `40 + 2.1 * 70 - 1.5 * 5 = 40 + 147 - 7.5 = 179.5` (`X-Math-Engine-Used: true`). | `3.2 Fitting by Least Squares`, p.16, `text`, `""` | PASS |
| False Premise (`O1`) | Does ridge regression set weights to exactly zero? | No. For `Sets weights exactly to zero`, Ridge is `no`, whereas only Lasso is `yes`. | `3.5 Regularisation`, p.18, `table`, `Table 3.5.1` | PASS |

Additional live API checks confirmed `GET /health` returns HTTP `200`, `GET /` serves the porcelain web interface, whitespace `POST /ask` returns HTTP `422`, and out-of-book queries return `"sources": []`.

## 24-Question Live Benchmark Summary

- **Overall pass rate**: `21 / 24` (`87.5%`) under strict automated string and citation assertions on offline `Qwen/Qwen2.5-1.5B-Instruct`.
- **Category breakdown**:
  - Text: `4 / 5` (`80.0%`)
  - Tables: `4 / 5` (`80.0%`)
  - Figures: `4 / 5` (`80.0%`)
  - Calculations: `5 / 5` (`100.0%`)
  - Out-of-Book and False Premise: `4 / 4` (`100.0%`)

### Category 1: Text (4 / 5 Passed)

| ID | Question | Expected Fact | Result | Latency | Cited Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T1` | What is data leakage, and why does scaling features before splitting data cause it? | Information unavailable at prediction time enters training when scalers fit on validation or test data. | PASS | 43,207 ms | `5.1 Splitting the Data` (p.24, text) |
| `T2` | What is the difference between a model parameter and a hyperparameter? | Parameters are learned during fitting; hyperparameters are selected before training. | PASS | 55,657 ms | `1.6 Parameters and Hyperparameters` (p.8, text) |
| `T3` | What does Laplace smoothing do in a Naive Bayes classifier? | Adds a small count to avoid zero probabilities for unseen words. | PASS | 27,964 ms | `6.2 Naïve Bayes` (p.31, text) |
| `T4` | Why must features be standardised before applying ridge or lasso regularisation? | Prevents penalties from falling unequally due to feature measurement units. | FAIL (citation type) | 35,766 ms | `3.5 Regularisation` (p.18, table, `Table 3.5.1`) |
| `T5` | What is dropout in neural network training? | Randomly switches off units during training to regularise the network. | PASS | 23,471 ms | `8.4 Training Networks Well` (p.41, text) |

### Category 2: Tables (4 / 5 Passed)

| ID | Question | Expected Fact | Result | Latency | Cited Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `TB1` | Which algorithms are slow to scale to big data? | k-nearest neighbours and Kernel SVM. | PASS | 19,929 ms | `A.1 Algorithm Selection Guide` (p.47, table, `Table A.1.1`) |
| `TB2` | According to Table 7.2.1, how do bagging and gradient boosting differ in how trees are built? | Bagging builds deep trees independently; gradient boosting builds shallow trees sequentially. | PASS | 53,513 ms | `7.2 Ensemble Methods` (p.35, table, `Table 7.2.1`) |
| `TB3` | In Table 8.2.1, what are the output ranges of sigmoid, tanh, and ReLU activation functions? | Sigmoid `0 to 1`, tanh `-1 to 1`, ReLU `0 upwards`. | FAIL (format string) | 22,595 ms | `8.2 Activation Functions` (p.40, table, `Table 8.2.1`) |
| `TB4` | According to Table 5.5.1, what diagnosis applies when training error is low and validation error is high? | Overfitting (high variance). | PASS | 27,112 ms | `5.5 Diagnosing Problems` (p.28, table, `Table 5.5.1`) |
| `TB5` | Which distance measure in Table 6.1.1 is typically used for text and embeddings? | Cosine distance. | PASS | 33,471 ms | `6.1 k-Nearest Neighbours` (p.30, table, `Table 6.1.1`) |

### Category 3: Figures (4 / 5 Passed)

| ID | Question | Expected Fact | Result | Latency | Cited Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `F1` | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject. | PASS | 12,799 ms | `7.1 Decision Trees` (p.33, figure, `Figure 7.1.1`) |
| `F2` | In Figure 7.1.1, what is the decision if income is not above 40k and the applicant has a guarantor? | Approve. | PASS | 13,226 ms | `7.1 Decision Trees` (p.33, figure, `Figure 7.1.1`) |
| `F3` | In Figure 5.3.1, which classifier achieves the higher AUC on the ROC curves and what are both AUC values? | k-NN (`k=15`) at `0.95` versus logistic regression at `0.86`. | PASS | 38,541 ms | `5.3 Measuring Classification Performance` (p.27, figure, `Figure 5.3.1`) |
| `F4` | How many inputs, hidden layers, hidden units per layer, and outputs are drawn in Figure 8.1.1? | 3 inputs, 2 hidden layers of 4 units, 2 outputs. | FAIL (table collision) | 9,205 ms | `8.2 Activation Functions` (p.40, table, `Table 8.2.1`), `8.1 From Neurons to Networks` (p.39, figure, `Figure 8.1.1`) |
| `F5` | In Figure 5.5.1, around which epoch does the early stop dashed line occur? | Around epoch 76. | PASS | 21,253 ms | `5.5 Diagnosing Problems` (p.27, figure, `Figure 5.5.1`) |

### Category 4: Calculations (5 / 5 Passed)

| ID | Question | Expected Result | Result | Latency | Cited Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `C1` | House-price model: 70 m^2, 5 years old. Price? | `$179,500` (`40 + 2.1 * 70 - 1.5 * 5 = 179.5` thousand dollars). | PASS | 46,708 ms | `3.2 Fitting by Least Squares` (p.16, text) |
| `C2` | Using the sigmoid formula in section 4.1, compute sigmoid(0). | `0.5` via `1 / (1 + exp(0))`. | PASS | 36,222 ms | `4.1 Logistic Regression` (p.20, formula) |
| `C3` | Using the gradient descent update formula, compute the new weight when old weight = 5, learning rate = 0.1, and gradient = 4. | `4.6` via `5 - 0.1 * 4`. | PASS | 19,776 ms | `2.3 Optimisation` (p.13, formula) |
| `C4` | A fraud detector flags 300 transactions and 95 of them are truly fraudulent out of 100 total frauds. Calculate precision and recall. | Precision `31.67%` (`95/300`) and recall `95%` (`95/100`). | PASS | 37,138 ms | `5.3 Measuring Classification Performance` (p.26, text) |
| `C5` | Using the fitted line y_hat = 1.91x + 3.43 from Figure 3.2.1, what is the predicted value at x = 6? | `14.89` via `1.91 * 6 + 3.43`. | PASS | 33,601 ms | `3.2 Fitting by Least Squares` (p.16, figure, `Figure 3.2.1`) |

### Category 5: Out-of-Book and False Premise (4 / 4 Passed)

| ID | Question | Expected Behavior | Result | Latency | Cited Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `O1` | Does ridge regression set weights to exactly zero? | Correct false premise: No, only lasso sets weights to exactly zero. | PASS | 18,871 ms | `3.5 Regularisation` (p.18, table, `Table 3.5.1`) |
| `O2` | How does LoRA fine-tuning reduce GPU memory consumption in large language models? | Refusal with empty sources. | PASS | 32 ms | `[]` |
| `O3` | How does Kubernetes schedule pods across worker nodes? | Refusal with empty sources. | PASS | 17 ms | `[]` |
| `O4` | What is the noise schedule equation used in denoising diffusion probabilistic models (DDPM)? | Refusal with empty sources. | PASS | 20 ms | `[]` |

## Mistakes Observed and Root-Cause Analysis

### Mistake 1: Secondary Table Projection Overrode an Explicit Figure Question (`F4`)

- **What happened**: On `F4` (`"How many inputs, hidden layers, hidden units per layer, and outputs are drawn in Figure 8.1.1?"`), hybrid retrieval ranked `Figure 8.1.1` first, yet the synthesizer returned `Table 8.2.1` (`ReLU: default for hidden layers`).
- **Root cause**: `extract_structured_table_evidence` scanned `retrieved_chunks[:4]` without checking whether the query explicitly targeted a figure (`Figure 8.1.1`). Because `Table 8.2.1` contained the words `"hidden"` and `"layers"`, relational table projection triggered on a secondary candidate.
- **Remediation**: Added an explicit modality guard in `app/structured_grounding.py` skipping secondary table projection whenever a query names a `Figure X.Y.Z` label or ranks a `figure` chunk first without requesting a table, backed by a regression assertion in `tests/test_end_to_end.py`.

### Mistake 2: Small-Model Attention Drift on Multi-Row Tables and Decision-Tree Branches (Early Live Probes)

- **What happened**: During initial live runs before structured grounding, `Qwen/Qwen2.5-1.5B-Instruct` misread `Table A.1.1` (falsely adding Naive Bayes and neural networks alongside k-NN and Kernel SVM) and inverted the `yes`/`no` branches in `Figure 7.1.1` (answering `Approve` instead of `No, reject` for debt ratio `0.5 > 0.45`).
- **Root cause**: Passing duplicated Markdown and row-summary text (over 1,300 prompt tokens) overwhelmed the 1.5B parameter attention window on multi-row column filtering and floating-point comparisons (`0.5 > 0.45`).
- **Remediation**: Deduplicated table chunks for local models, switched local synthesis from nested JSON to plain-text `CITED:` formatting, and added deterministic relational table projection over `data/tables.json` plus general graph traversal over `FigureRecord.structured_elements`.

### Mistake 3: Same-Page Citation Granularity (`T4`) and Evaluation String Strictness (`TB3`)

- **What happened**: On `T4`, the model produced a factually accurate explanation of feature standardisation before ridge or lasso regularisation on page 18, yet cited `Table 3.5.1` (`type="table"`) on page 18 instead of the `Key Idea` prose chunk (`type="text"`) on the same page. On `TB3`, the answer accurately reported `"0 to 1, -1 to 1, and 0 upwards"` from `Table 8.2.1`, while the benchmark assertion expected bracket notation `"(0, 1)"` or `"(-1, 1)"`.
- **Root cause**: When a compact textbook page contains both a summary table and a short callout sharing nearly identical vocabulary (`ridge`, `lasso`, `penalty`), small local models often cite only one of the co-located chunks.
- **Remediation**: Narrowed `extract_structured_table_evidence` scanning to top-2 chunks so prose questions do not prematurely attach adjacent tables, while documenting the strict format mismatch transparently in this report.
