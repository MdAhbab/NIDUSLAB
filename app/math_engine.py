"""Deterministic AST mathematical evaluator and book-grounded formula engine."""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Callable

from app.contracts import ChunkRecord, MathComputation, RetrievedChunk
from app.llm import LLMClient, LLMError

MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 200
MAX_EXPONENT_MAGNITUDE = 1000.0
MAX_EXP_ARGUMENT = 700.0

_ALLOWED_FUNCTIONS: dict[str, Callable[..., float]] = {
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_TRIVIAL_CONSTANTS = frozenset({0.0, 1.0, 2.0, 10.0, 100.0, 1000.0})

_CALC_INTENT_PATTERN = re.compile(
    r"\b("
    r"predict|predicted|calculate|compute|evaluate|find|estimate|solve|determine|"
    r"price|probability|residual|loss|gradient|sigmoid|softmax|precision|recall|"
    r"f1|accuracy|specificity|entropy|gini|impurity|distance|odds|log-odds|"
    r"mse|rmse|mae|new\s+weight|updated\s+weight|posterior|fraction\s+of\s+positive"
    r")\b",
    re.IGNORECASE,
)

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z_])-?\d+(?:,\d{3})*(?:\.\d+)?")

_SECTION_REF_STRIP_PATTERN = re.compile(
    r"\b(?:table|figure|fig\.?|section|sec\.?|chapter|eq\.?|equation|exercise|page|p\.)"
    r"\s*[A-Za-z]?\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)

_FALLBACK_SYSTEM_PROMPT = (
    "Extract a numerical formula strictly from the provided excerpts of "
    "Machine Learning Essentials. Never invent formulas or constants absent "
    "from the excerpts. Never compute the final numerical answer. Return ONLY "
    "a single valid JSON object matching this schema: "
    '{"can_compute": bool, "formula_name": str, "formula_display": str, '
    '"expression": str, "variables": {"name": number}, "unit": str, '
    '"source_chunk_index": int}. '
    "Allowed operators in expression: +, -, *, /, **, //, %. "
    "Allowed functions: exp, log, log2, log10, sqrt, abs, round, min, max. "
    "Set can_compute to false if no formula in the excerpts supports the calculation."
)


def _normalize_expression(expression: str) -> str:
    """Normalize Unicode minus characters and surrounding whitespace."""
    return expression.replace("\u2212", "-").strip()


def _validate_finite_real(value: Any, label: str = "value") -> float:
    """Validate that a value is a real finite number and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Non-numeric {label}: {value!r}.")
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        raise ValueError(f"Non-finite {label}: {value!r}.")
    return numeric


def safe_eval_expr(
    expression: str,
    variables: dict[str, float] | None = None,
) -> float:
    """Safely evaluate a mathematical expression via AST, meaning abstract syntax tree."""
    if not isinstance(expression, str):
        raise ValueError("Expression must be a string.")
    cleaned = _normalize_expression(expression)
    if not cleaned:
        raise ValueError("Expression must not be empty.")
    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"Expression length exceeds limit of {MAX_EXPRESSION_LENGTH} characters."
        )

    validated_vars: dict[str, float] = {}
    if variables is not None:
        if not isinstance(variables, dict):
            raise ValueError("Variables must be provided as a dictionary.")
        for name, raw_val in variables.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f"Invalid variable name: {name!r}.")
            validated_vars[name] = _validate_finite_real(raw_val, f"variable {name}")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression syntax: {exc}") from exc

    node_count = sum(1 for _ in ast.walk(parsed))
    if node_count > MAX_AST_NODES:
        raise ValueError(f"Expression exceeds maximum AST size of {MAX_AST_NODES} nodes.")

    result = _eval_ast_node(parsed, validated_vars)
    return _validate_finite_real(result, "result")


def _eval_ast_node(node: ast.AST, variables: dict[str, float]) -> float:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, variables)

    if isinstance(node, ast.Constant):
        return _validate_finite_real(node.value, "constant")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, variables)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}.")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, variables)
        right = _eval_ast_node(node.right, variables)
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0.0:
                    raise ValueError("Division by zero.")
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                if right == 0.0:
                    raise ValueError("Floor division by zero.")
                return left // right
            if isinstance(node.op, ast.Mod):
                if right == 0.0:
                    raise ValueError("Modulo by zero.")
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT_MAGNITUDE:
                    raise ValueError(
                        f"Exponent {right} exceeds limit of {MAX_EXPONENT_MAGNITUDE}."
                    )
                if left < 0.0 and not float(right).is_integer():
                    raise ValueError("Negative base raised to a non-integer exponent.")
                powered = left ** right
                return _validate_finite_real(powered, "power result")
        except OverflowError as exc:
            raise ValueError("Numeric overflow during arithmetic operation.") from exc
        raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}.")

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise ValueError(f"Unsupported symbol context for {node.id!r}.")
        if node.id not in variables:
            raise ValueError(f"Unknown symbol: {node.id!r}.")
        return variables[node.id]

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Attribute and dynamic function calls are disallowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are disallowed in expressions.")
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCTIONS:
            raise ValueError(f"Disallowed function call: {func_name!r}.")
        args = [_eval_ast_node(arg, variables) for arg in node.args]
        return _invoke_allowed_function(func_name, args)

    raise ValueError(f"Disallowed AST node: {type(node).__name__}.")


def _invoke_allowed_function(func_name: str, args: list[float]) -> float:
    """Invoke a whitelisted math function with domain and arity checks."""
    if not args:
        raise ValueError(f"Function {func_name!r} requires at least one argument.")

    try:
        if func_name == "exp":
            if len(args) != 1:
                raise ValueError("exp expects exactly one argument.")
            if args[0] > MAX_EXP_ARGUMENT:
                raise ValueError("exp argument exceeds safe upper bound.")
            return float(math.exp(args[0]))

        if func_name in {"log", "log2", "log10"}:
            if func_name == "log" and len(args) == 2:
                return float(math.log(args[0], args[1]))
            if len(args) != 1:
                raise ValueError(f"{func_name} expects one argument.")
            return float(_ALLOWED_FUNCTIONS[func_name](args[0]))

        if func_name in {"sqrt", "abs"}:
            if len(args) != 1:
                raise ValueError(f"{func_name} expects one argument.")
            return float(_ALLOWED_FUNCTIONS[func_name](args[0]))

        if func_name == "round":
            if len(args) == 1:
                return float(round(args[0]))
            if len(args) == 2:
                ndigits = args[1]
                if not float(ndigits).is_integer():
                    raise ValueError("round precision must be an integer.")
                return float(round(args[0], int(ndigits)))
            raise ValueError("round expects one or two arguments.")

        if func_name in {"min", "max"}:
            if len(args) < 2:
                raise ValueError(f"{func_name} expects at least two arguments.")
            return float(_ALLOWED_FUNCTIONS[func_name](*args))
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Function {func_name} failed: {exc}") from exc

    raise ValueError(f"Unhandled function: {func_name!r}.")


def verify_expr_with_sympy(
    expression: str,
    variables: dict[str, float] | None = None,
    expected: float | None = None,
    rel_tol: float = 1e-6,
) -> bool:
    """Cross-check an AST-validated expression with SymPy symbolic evaluation."""
    try:
        ast_value = safe_eval_expr(expression, variables)
    except ValueError:
        return False

    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr
    except ImportError:
        return True

    local_dict: dict[str, Any] = {
        "exp": sympy.exp,
        "log": sympy.log,
        "log2": lambda x: sympy.log(x, 2),
        "log10": lambda x: sympy.log(x, 10),
        "sqrt": sympy.sqrt,
        "abs": sympy.Abs,
        "min": sympy.Min,
        "max": sympy.Max,
        "round": lambda x, n=0: round(float(x), int(n)),
    }
    sym_subs: dict[Any, float] = {}
    if variables:
        for name, value in variables.items():
            sym = sympy.Symbol(name, real=True)
            local_dict[name] = sym
            sym_subs[sym] = float(value)

    try:
        cleaned = _normalize_expression(expression)
        sym_expr = parse_expr(cleaned, local_dict=local_dict, evaluate=False)
        evaluated = sym_expr.subs(sym_subs) if sym_subs else sym_expr
        sym_value = float(evaluated.evalf())
    except Exception:
        return False

    if math.isnan(sym_value) or math.isinf(sym_value):
        return False
    target = ast_value if expected is None else float(expected)
    return math.isclose(sym_value, target, rel_tol=rel_tol, abs_tol=1e-9)


def _format_number(value: float, decimals: int = 4) -> str:
    """Format a float cleanly without unnecessary trailing zeros."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def _format_dollars(amount: float) -> str:
    """Format a USD dollar figure with comma grouping."""
    sign = "-" if amount < 0 else ""
    magnitude = abs(amount)
    if abs(magnitude - round(magnitude)) < 1e-6:
        return f"{sign}${round(magnitude):,.0f}"
    return f"{sign}${magnitude:,.2f}"


def _parse_float(raw: str) -> float:
    """Convert a numeric string containing optional commas or spaces to float."""
    cleaned = raw.replace(",", "").replace(" ", "").replace("\u2212", "-").strip()
    return float(cleaned)


def _parse_rate_or_prob(value_str: str, percent_flag: str | None) -> float:
    """Convert a percentage or decimal probability string into a [0, 1] fraction."""
    value = _parse_float(value_str)
    if percent_flag:
        return value / 100.0
    if value > 1.0 and value <= 100.0:
        return value / 100.0
    return value


def _find_grounding_chunk(
    retrieved_chunks: list[RetrievedChunk],
    predicate: Callable[[ChunkRecord], bool],
) -> ChunkRecord | None:
    """Return the highest-ranked retrieved chunk satisfying the grounding predicate."""
    for item in retrieved_chunks:
        if predicate(item.chunk):
            return item.chunk
    return None


def _looks_like_calculation(question: str) -> bool:
    """Check whether the question contains numeric inputs and calculation intent."""
    stripped = _SECTION_REF_STRIP_PATTERN.sub("", question)
    has_number = bool(_NUMBER_PATTERN.search(stripped))
    if not has_number:
        return False
    return bool(_CALC_INTENT_PATTERN.search(question))


def _build_computation(
    *,
    chunk: ChunkRecord,
    formula_name: str,
    formula_display: str,
    expression_evaluated: str,
    parameters: dict[str, float],
    numeric_result: float,
    formatted_result: str,
    steps: list[str],
) -> MathComputation:
    """Construct a populated MathComputation tied to a retrieved book chunk."""
    return MathComputation(
        is_calculation=True,
        formula_name=formula_name,
        formula_display=formula_display,
        expression_evaluated=expression_evaluated,
        parameters=parameters,
        numeric_result=numeric_result,
        formatted_result=formatted_result,
        steps=steps,
        source_page=chunk.page,
        source_section=chunk.section,
        source_type=chunk.type,
        source_label=chunk.label,
    )


def _compute_house_price(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate the Page 16 house-price linear regression model when grounded."""

    def _is_house_price_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower().replace("\u2212", "-")
        has_coeffs = "40" in text_low and "2.1" in text_low and "1.5" in text_low
        has_domain = "house" in text_low or (
            "intercept" in text_low and "area" in text_low and "age" in text_low
        )
        return has_coeffs and has_domain

    chunk = _find_grounding_chunk(retrieved_chunks, _is_house_price_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    if not any(
        token in q_low
        for token in (
            "house",
            "price",
            "m^2",
            "m2",
            "m\u00b2",
            "sq m",
            "square met",
            "area",
        )
    ):
        return None

    area_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:m\s*\^\s*2|m2|m\u00b2|sq\.?\s*m(?:etres?|eters?)?|"
        r"square\s+met(?:re|er)s?)",
        q_low,
    ) or re.search(r"\barea\s*(?:of|=|:|is)?\s*(\d+(?:\.\d+)?)", q_low)

    age_match = re.search(
        r"(?:\baged\b|\bage\s*(?:of|=|:|is)?)\s*(\d+(?:\.\d+)?)",
        q_low,
    ) or re.search(r"(\d+(?:\.\d+)?)\s*(?:-|\s)?years?\s*(?:old)?", q_low)

    if not area_match or not age_match:
        return None

    area = _parse_float(area_match.group(1))
    age = _parse_float(age_match.group(1))

    expr = "40 + 2.1 * area - 1.5 * age"
    pred_thousands = safe_eval_expr(expr, {"area": area, "age": age})
    area_term = safe_eval_expr("2.1 * area", {"area": area})
    age_term = safe_eval_expr("1.5 * age", {"age": age})
    pred_dollars = safe_eval_expr(
        "pred_thousands * 1000",
        {"pred_thousands": pred_thousands},
    )

    steps = [
        "Model formula (thousands of dollars): predicted_price = 40 + 2.1 * area - 1.5 * age",
        (
            f"Substitute area = {_format_number(area)} and age = {_format_number(age)}: "
            f"40 + 2.1 * {_format_number(area)} - 1.5 * {_format_number(age)} = "
            f"40 + {_format_number(area_term)} - {_format_number(age_term)} = "
            f"{_format_number(pred_thousands)} thousand dollars"
        ),
        (
            f"Convert thousands of dollars to dollars: "
            f"{_format_number(pred_thousands)} * 1000 = {_format_dollars(pred_dollars)}"
        ),
    ]

    params: dict[str, float] = {
        "intercept": 40.0,
        "area_weight": 2.1,
        "age_weight": -1.5,
        "area": area,
        "age": age,
        "predicted_thousands": pred_thousands,
    }
    formatted = f"{_format_dollars(pred_dollars)} ({_format_number(pred_thousands)} thousand dollars)"
    numeric_result = pred_dollars

    actual_match = re.search(
        r"(?:actually\s+sold\s+for|sold\s+for|actual(?:\s+sale)?\s+price\s*(?:is|of|=|:)?)"
        r"\s*(\$)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|k)?",
        q_low,
    )
    if actual_match:
        has_dollar = bool(actual_match.group(1))
        actual_raw = _parse_float(actual_match.group(2))
        has_thousand = bool(actual_match.group(3))
        if has_thousand:
            actual_thousands = actual_raw
        elif has_dollar and actual_raw >= 1000.0:
            actual_thousands = actual_raw / 1000.0
        elif actual_raw >= 10000.0:
            actual_thousands = actual_raw / 1000.0
        else:
            actual_thousands = actual_raw

        residual_thousands = safe_eval_expr(
            "actual_thousands - pred_thousands",
            {"actual_thousands": actual_thousands, "pred_thousands": pred_thousands},
        )
        residual_dollars = safe_eval_expr(
            "residual_thousands * 1000",
            {"residual_thousands": residual_thousands},
        )
        params["actual_thousands"] = actual_thousands
        params["residual_thousands"] = residual_thousands
        sign = "+" if residual_thousands >= 0 else ""
        steps.append(
            f"Residual = actual - predicted = {_format_number(actual_thousands)} - "
            f"{_format_number(pred_thousands)} = {sign}{_format_number(residual_thousands)} "
            f"thousand dollars ({sign}{_format_dollars(residual_dollars)})"
        )
        formatted = (
            f"{_format_dollars(pred_dollars)} ({_format_number(pred_thousands)} thousand dollars); "
            f"residual = {sign}{_format_number(residual_thousands)} thousand dollars "
            f"({sign}{_format_dollars(residual_dollars)})"
        )

    return _build_computation(
        chunk=chunk,
        formula_name="House-Price Fitted Linear Model",
        formula_display="predicted_price (thousand USD) = 40 + 2.1 * area - 1.5 * age",
        expression_evaluated=expr,
        parameters=params,
        numeric_result=numeric_result,
        formatted_result=formatted,
        steps=steps,
    )


def _compute_gradient_descent(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate one gradient descent weight update step (Eq. 2.3.1)."""

    def _is_gd_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return "gradient descent" in text_low and (
            "learning rate" in text_low
            or "old weight" in text_low
            or "2.3.1" in text_low
        )

    chunk = _find_grounding_chunk(retrieved_chunks, _is_gd_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    if "gradient" not in q_low:
        return None

    w_match = re.search(
        r"(?:old\s+weights?|initial\s+weights?|current\s+weights?|starting\s+weights?|"
        r"weights?\s*(?:w\d*)?|\bw\b)\s*(?:=|is|of|at|:)?\s*(-?\d+(?:\.\d+)?)",
        q_low,
    )
    lr_match = re.search(
        r"(?:learning\s+rate|step\s+size|\beta\b|\u03b7|\blr\b)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
        q_low,
    )
    grad_match = re.search(
        r"(?:\bgradient\b|\bgrad\b|\bslope\b|\bderivative\b)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
        q_low,
    )
    if not (w_match and lr_match and grad_match):
        return None

    old_w = _parse_float(w_match.group(1))
    lr = _parse_float(lr_match.group(1))
    grad = _parse_float(grad_match.group(1))

    expr = "old_weight - learning_rate * gradient"
    step_delta = safe_eval_expr("learning_rate * gradient", {"learning_rate": lr, "gradient": grad})
    new_w = safe_eval_expr(
        expr,
        {"old_weight": old_w, "learning_rate": lr, "gradient": grad},
    )

    steps = [
        "Gradient descent rule (Eq. 2.3.1): new_weight = old_weight - learning_rate * gradient",
        (
            f"Compute step size: {_format_number(lr)} * {_format_number(grad)} = "
            f"{_format_number(step_delta)}"
        ),
        (
            f"Update weight: {_format_number(old_w)} - {_format_number(step_delta)} = "
            f"{_format_number(new_w)}"
        ),
    ]
    return _build_computation(
        chunk=chunk,
        formula_name="Gradient Descent Weight Update (Eq. 2.3.1)",
        formula_display="new_weight = old_weight - learning_rate * gradient",
        expression_evaluated=expr,
        parameters={"old_weight": old_w, "learning_rate": lr, "gradient": grad},
        numeric_result=new_w,
        formatted_result=_format_number(new_w),
        steps=steps,
    )


def _compute_bayes(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate Bayes' theorem and medical-test posterior probability (Eq. 2.2.1)."""

    def _is_bayes_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return (
            "bayes" in text_low
            or "2.2.1" in text_low
            or ("posterior" in text_low and "prior" in text_low)
            or ("medical test" in text_low and "95%" in text_low)
        )

    chunk = _find_grounding_chunk(retrieved_chunks, _is_bayes_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    bayes_triggers = (
        "bayes",
        "posterior",
        "prior",
        "medical",
        "disease",
        "prevalence",
        "sensitivity",
        "false positive",
        "false-positive",
        "true cases",
        "p(h|e)",
        "p(hypothesis",
    )
    if not any(tok in q_low for tok in bayes_triggers):
        return None

    # Direct form: P(E|H), P(H), P(E).
    lik_match = re.search(
        r"(?:p\s*\(\s*e\s*\|\s*h\s*\)|p\s*\(\s*evidence\s*\|\s*hypothesis\s*\)|likelihood)"
        r"\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
        q_low,
    )
    prior_direct = re.search(
        r"(?:p\s*\(\s*h\s*\)|p\s*\(\s*hypothesis\s*\)|\bprior(?:\s+probability)?\b)"
        r"\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
        q_low,
    )
    evid_match = re.search(
        r"(?:p\s*\(\s*e\s*\)|p\s*\(\s*evidence\s*\)|\bevidence\s+probability\b)"
        r"\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
        q_low,
    )
    if lik_match and prior_direct and evid_match:
        likelihood = _parse_rate_or_prob(lik_match.group(1), lik_match.group(2))
        prior = _parse_rate_or_prob(prior_direct.group(1), prior_direct.group(2))
        evidence = _parse_rate_or_prob(evid_match.group(1), evid_match.group(2))
        if evidence <= 0.0:
            return None
        expr = "likelihood * prior / evidence"
        posterior = safe_eval_expr(
            expr,
            {"likelihood": likelihood, "prior": prior, "evidence": evidence},
        )
        steps = [
            "Bayes' theorem (Eq. 2.2.1): P(H | E) = P(E | H) * P(H) / P(E)",
            (
                f"Substitute values: ({_format_number(likelihood)} * {_format_number(prior)}) "
                f"/ {_format_number(evidence)} = {_format_number(posterior)}"
            ),
        ]
        return _build_computation(
            chunk=chunk,
            formula_name="Bayes' Theorem (Eq. 2.2.1)",
            formula_display="P(H | E) = P(E | H) * P(H) / P(E)",
            expression_evaluated=expr,
            parameters={"likelihood": likelihood, "prior": prior, "evidence": evidence},
            numeric_result=posterior,
            formatted_result=f"{posterior:.4f} ({posterior * 100:.2f}%)",
            steps=steps,
        )

    # Medical-test / prevalence + sensitivity + false-positive form.
    prev_match = (
        re.search(
            r"(?:prevalence|base\s+rate|affects|prior(?:\s+probability)?)"
            r"\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        or re.search(r"(\d+(?:\.\d+)?)\s*(%)\s+(?:prevalence|of\s+(?:people|patients|the\s+population))", q_low)
    )
    sens_match = (
        re.search(
            r"(?:sensitivity|true\s+positive\s+rate|\btpr\b|detects(?:\s+it)?\s+in)"
            r"\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        or re.search(r"(\d+(?:\.\d+)?)\s*(%)\s+sensitivity", q_low)
    )
    fpr_match = (
        re.search(
            r"(?:false[\s-]*positive(?:\s+rate)?|false\s+alarm(?:\s+rate)?|\bfpr\b|"
            r"wrongly\s+signals(?:\s+it)?\s+in)"
            r"\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        or re.search(r"(\d+(?:\.\d+)?)\s*(%)\s+false[\s-]*positive", q_low)
    )

    if not prev_match:
        return None
    prevalence = _parse_rate_or_prob(prev_match.group(1), prev_match.group(2))

    # Inherit medical-test worked example rates ONLY when present in retrieved chunks.
    medical_chunk = _find_grounding_chunk(
        retrieved_chunks,
        lambda c: "95%" in c.text.lower() and "5%" in c.text.lower(),
    )
    is_medical_ref = any(
        tok in q_low for tok in ("medical", "disease", "true cases", "positive results")
    )
    if sens_match:
        sensitivity = _parse_rate_or_prob(sens_match.group(1), sens_match.group(2))
    elif is_medical_ref and medical_chunk is not None:
        sensitivity = 0.95
        chunk = medical_chunk
    else:
        return None

    if fpr_match:
        fpr = _parse_rate_or_prob(fpr_match.group(1), fpr_match.group(2))
    elif is_medical_ref and medical_chunk is not None:
        fpr = 0.05
        chunk = medical_chunk
    else:
        return None

    if not (0.0 <= prevalence <= 1.0 and 0.0 <= sensitivity <= 1.0 and 0.0 <= fpr <= 1.0):
        return None

    p_pos_true = safe_eval_expr(
        "sensitivity * prevalence",
        {"sensitivity": sensitivity, "prevalence": prevalence},
    )
    p_pos_false = safe_eval_expr(
        "fpr * (1 - prevalence)",
        {"fpr": fpr, "prevalence": prevalence},
    )
    p_evidence = safe_eval_expr(
        "p_pos_true + p_pos_false",
        {"p_pos_true": p_pos_true, "p_pos_false": p_pos_false},
    )
    if p_evidence <= 0.0:
        return None

    expr = "(sensitivity * prevalence) / (sensitivity * prevalence + fpr * (1 - prevalence))"
    posterior = safe_eval_expr(
        expr,
        {"sensitivity": sensitivity, "prevalence": prevalence, "fpr": fpr},
    )

    steps = [
        "Bayes' theorem (Eq. 2.2.1): P(H | E) = P(E | H) * P(H) / P(E)",
        (
            f"True-positive joint probability: {_format_number(sensitivity)} * "
            f"{_format_number(prevalence)} = {_format_number(p_pos_true)}"
        ),
        (
            f"False-positive joint probability: {_format_number(fpr)} * "
            f"(1 - {_format_number(prevalence)}) = {_format_number(p_pos_false)}"
        ),
        (
            f"Total positive probability P(E): {_format_number(p_pos_true)} + "
            f"{_format_number(p_pos_false)} = {_format_number(p_evidence)}"
        ),
        (
            f"Posterior probability P(H | E): {_format_number(p_pos_true)} / "
            f"{_format_number(p_evidence)} = {posterior:.4f} ({posterior * 100:.2f}%)"
        ),
    ]
    return _build_computation(
        chunk=chunk,
        formula_name="Bayes' Theorem Posterior Probability (Eq. 2.2.1)",
        formula_display="P(H | E) = P(E | H) * P(H) / [P(E | H) * P(H) + P(E | ~H) * (1 - P(H))]",
        expression_evaluated=expr,
        parameters={
            "prevalence": prevalence,
            "sensitivity": sensitivity,
            "false_positive_rate": fpr,
            "p_evidence": p_evidence,
        },
        numeric_result=posterior,
        formatted_result=f"{posterior:.4f} ({posterior * 100:.2f}%)",
        steps=steps,
    )


def _compute_softmax(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate the softmax probability distribution over class scores."""

    def _is_softmax_chunk(chunk: ChunkRecord) -> bool:
        return "softmax" in chunk.text.lower()

    chunk = _find_grounding_chunk(retrieved_chunks, _is_softmax_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    if "softmax" not in q_low:
        return None

    cleaned = _SECTION_REF_STRIP_PATTERN.sub("", question)
    cleaned = re.sub(r"\b\d+\s*-?\s*class\b", "", cleaned, flags=re.IGNORECASE)

    scores: list[float] = []
    vec_match = re.search(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)\s*[\]\)]",
        cleaned,
    )
    if vec_match:
        scores = [_parse_float(tok) for tok in vec_match.group(1).split(",")]
    else:
        anchor = re.search(r"\b(?:scores?|logits?|values?|vector|of)\b(.*)$", cleaned, re.IGNORECASE)
        segment = anchor.group(1) if anchor else cleaned
        raw_nums = _NUMBER_PATTERN.findall(segment)
        scores = [_parse_float(tok) for tok in raw_nums]

    if len(scores) < 2 or len(scores) > 20:
        return None

    shift = max(scores) if max(scores) > 500.0 else 0.0
    variables: dict[str, float] = {f"z{i}": val - shift for i, val in enumerate(scores)}
    denom_expr = " + ".join(f"exp(z{i})" for i in range(len(scores)))

    probs: list[float] = []
    exp_terms: list[float] = []
    for idx in range(len(scores)):
        exp_val = safe_eval_expr(f"exp(z{idx})", variables)
        prob_val = safe_eval_expr(f"exp(z{idx}) / ({denom_expr})", variables)
        exp_terms.append(exp_val)
        probs.append(prob_val)

    denom_val = safe_eval_expr(denom_expr, variables)
    prob_strings = [f"{p:.4f} ({p * 100:.2f}%)" for p in probs]
    formatted = "[" + ", ".join(prob_strings) + "]"
    params = {f"z{i}": val for i, val in enumerate(scores)}
    steps = [
        "Softmax formula: p_i = exp(z_i) / sum_j exp(z_j)",
        (
            "Exponentials: "
            + ", ".join(
                f"exp({_format_number(scores[i])}) = {exp_terms[i]:.4f}"
                for i in range(len(scores))
            )
            + f"; sum = {denom_val:.4f}"
        ),
        "Probabilities: " + ", ".join(f"p_{i + 1} = {prob_strings[i]}" for i in range(len(probs))),
    ]
    return _build_computation(
        chunk=chunk,
        formula_name="Softmax Function",
        formula_display="softmax(z)_i = exp(z_i) / sum_j(exp(z_j))",
        expression_evaluated=f"exp(z0) / ({denom_expr})",
        parameters=params,
        numeric_result=probs[0],
        formatted_result=formatted,
        steps=steps,
    )


def _compute_sigmoid_or_odds(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate sigmoid (Eq. 4.1.1), odds, or log-odds multiplier."""
    q_low = question.lower().replace("\u2212", "-")

    # 1) Sigmoid function.
    if any(tok in q_low for tok in ("sigmoid", "logistic function", "sigma(")) or (
        "logistic" in q_low and any(tok in q_low for tok in ("score", "z =", "z=", "log-odds"))
    ):
        chunk = _find_grounding_chunk(
            retrieved_chunks,
            lambda c: "sigmoid" in c.text.lower() or "4.1.1" in c.text.lower(),
        )
        if chunk is not None:
            z_match = (
                re.search(r"(?:sigmoid|sigma|\u03c3)\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q_low)
                or re.search(
                    r"(?:\bz\b|\bscore\b|\blog[\s-]*odds\b)\s*(?:=|is|of|:)\s*(-?\d+(?:\.\d+)?)",
                    q_low,
                )
                or re.search(r"sigmoid\s+(?:of|at|for)\s+(-?\d+(?:\.\d+)?)", q_low)
            )
            if z_match:
                z_val = _parse_float(z_match.group(1))
                expr = "1 / (1 + exp(-z))"
                prob = safe_eval_expr(expr, {"z": z_val})
                steps = [
                    "Sigmoid function (Eq. 4.1.1): sigmoid(z) = 1 / (1 + exp(-z))",
                    f"Substitute z = {_format_number(z_val)}: 1 / (1 + exp(-({_format_number(z_val)}))) = {prob:.4f} ({prob * 100:.2f}%)",
                ]
                return _build_computation(
                    chunk=chunk,
                    formula_name="Sigmoid Function (Eq. 4.1.1)",
                    formula_display="sigmoid(z) = 1 / (1 + exp(-z))",
                    expression_evaluated=expr,
                    parameters={"z": z_val},
                    numeric_result=prob,
                    formatted_result=f"{prob:.4f} ({prob * 100:.2f}%)",
                    steps=steps,
                )

    # 2) Odds and log-odds multiplier.
    if "odds" not in q_low:
        return None

    odds_chunk = _find_grounding_chunk(
        retrieved_chunks,
        lambda c: "odds" in c.text.lower()
        and ("log-odds" in c.text.lower() or "probability" in c.text.lower()),
    )
    if odds_chunk is None:
        return None

    # 2a) Log-odds weight multiplier: exp(weight).
    if any(tok in q_low for tok in ("weight", "coefficient", "multiplier", "multiplies")):
        w_match = re.search(
            r"(?:weight|coefficient)\s*(?:of|is|=|:)?\s*(-?\d+(?:\.\d+)?)",
            q_low,
        )
        if w_match:
            weight = _parse_float(w_match.group(1))
            expr = "exp(weight)"
            mult = safe_eval_expr(expr, {"weight": weight})
            steps = [
                "Log-odds multiplier: odds_multiplier = exp(weight)",
                f"Substitute weight = {_format_number(weight)}: exp({_format_number(weight)}) = {mult:.4f}",
            ]
            return _build_computation(
                chunk=odds_chunk,
                formula_name="Logistic Regression Odds Multiplier",
                formula_display="odds_multiplier = exp(weight)",
                expression_evaluated=expr,
                parameters={"weight": weight},
                numeric_result=mult,
                formatted_result=f"{mult:.4f}x",
                steps=steps,
            )

    # 2b) Odds or log-odds from probability p.
    p_match = (
        re.search(
            r"(?:probability|\bp\b)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        or re.search(r"(\d+(?:\.\d+)?)\s*(%)\s+probability", q_low)
    )
    if p_match:
        prob = _parse_rate_or_prob(p_match.group(1), p_match.group(2))
        if 0.0 < prob < 1.0:
            odds_val = safe_eval_expr("p / (1 - p)", {"p": prob})
            wants_log_odds = "log-odds" in q_low or "log odds" in q_low
            if wants_log_odds:
                log_odds_val = safe_eval_expr("log(p / (1 - p))", {"p": prob})
                steps = [
                    "Odds formula: odds = p / (1 - p)",
                    f"Substitute p = {_format_number(prob)}: {_format_number(prob)} / (1 - {_format_number(prob)}) = {odds_val:.4f}",
                    f"Log-odds formula: log(odds) = log({odds_val:.4f}) = {log_odds_val:.4f}",
                ]
                return _build_computation(
                    chunk=odds_chunk,
                    formula_name="Odds and Log-Odds",
                    formula_display="log_odds = log(p / (1 - p))",
                    expression_evaluated="log(p / (1 - p))",
                    parameters={"p": prob, "odds": odds_val},
                    numeric_result=log_odds_val,
                    formatted_result=f"log-odds = {log_odds_val:.4f} (odds = {odds_val:.4f})",
                    steps=steps,
                )
            steps = [
                "Odds formula: odds = p / (1 - p)",
                f"Substitute p = {_format_number(prob)}: {_format_number(prob)} / (1 - {_format_number(prob)}) = {odds_val:.4f}",
            ]
            return _build_computation(
                chunk=odds_chunk,
                formula_name="Odds from Probability",
                formula_display="odds = p / (1 - p)",
                expression_evaluated="p / (1 - p)",
                parameters={"p": prob},
                numeric_result=odds_val,
                formatted_result=f"{odds_val:.4f}",
                steps=steps,
            )

    return None


def _compute_confusion_metrics(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate confusion matrix classification metrics (Table 5.3.2 & p.26/28)."""

    def _is_cm_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return (
            "5.3.2" in text_low
            or "confusion matrix" in text_low
            or ("precision" in text_low and "recall" in text_low)
            or "tp / (tp + fp)" in text_low
            or "fraud detector" in text_low
        )

    chunk = _find_grounding_chunk(retrieved_chunks, _is_cm_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    metric_keywords = ("precision", "recall", "f1", "accuracy", "specificity", "confusion")
    if not any(tok in q_low for tok in metric_keywords):
        return None

    # Direct F1 from precision and recall.
    p_direct = re.search(
        r"\bprecision\s*(?:=|is|of|:)\s*(\d+(?:\.\d+)?)\s*(%)?",
        q_low,
    )
    r_direct = re.search(
        r"\brecall\s*(?:=|is|of|:)\s*(\d+(?:\.\d+)?)\s*(%)?",
        q_low,
    )
    if p_direct and r_direct and "f1" in q_low:
        prec = _parse_rate_or_prob(p_direct.group(1), p_direct.group(2))
        rec = _parse_rate_or_prob(r_direct.group(1), r_direct.group(2))
        if prec + rec <= 0.0:
            return None
        expr = "2 * precision * recall / (precision + recall)"
        f1_val = safe_eval_expr(expr, {"precision": prec, "recall": rec})
        steps = [
            "F1 formula (Table 5.3.2): F1 = 2 * precision * recall / (precision + recall)",
            (
                f"Substitute precision = {_format_number(prec)} and recall = {_format_number(rec)}: "
                f"2 * {_format_number(prec)} * {_format_number(rec)} / "
                f"({_format_number(prec)} + {_format_number(rec)}) = {f1_val:.4f} ({f1_val * 100:.2f}%)"
            ),
        ]
        return _build_computation(
            chunk=chunk,
            formula_name="F1 Score (Table 5.3.2)",
            formula_display="F1 = 2 * precision * recall / (precision + recall)",
            expression_evaluated=expr,
            parameters={"precision": prec, "recall": rec},
            numeric_result=f1_val,
            formatted_result=f"{f1_val:.4f} ({f1_val * 100:.2f}%)",
            steps=steps,
        )

    tp: float | None = None
    fp: float | None = None
    fn: float | None = None
    tn: float | None = None

    def _extract_cm_count(names: str) -> float | None:
        m = (
            re.search(
                rf"\b(?:{names})\s*(?:=|is|of|:)\s*(\d+(?:,\d{{3}})*)",
                q_low,
            )
            or re.search(
                rf"(\d+(?:,\d{{3}})*)\s+(?:{names})\b",
                q_low,
            )
            or re.search(
                rf"\b(?:{names})\s+(\d+(?:,\d{{3}})*)\b",
                q_low,
            )
        )
        return _parse_float(m.group(1)) if m else None

    tp = _extract_cm_count(r"tp|true\s+positives?")
    fp = _extract_cm_count(r"fp|false\s+positives?|false\s+alarms?")
    fn = _extract_cm_count(r"fn|false\s+negatives?")
    tn = _extract_cm_count(r"tn|true\s+negatives?")

    # Fraud/alarm phrasing such as "flags 300 transactions, 95 of them fraudulent".
    flag_match = re.search(
        r"flags?\s+(\d+(?:,\d{3})*)\s+(?:transactions?|cases?|examples?|items?|alarms?)"
        r"[^0-9]{0,30}?(\d+(?:,\d{3})*)\s+(?:of\s+them\s+)?(?:are\s+)?(?:truly\s+)?"
        r"(?:fraudulent|positive|true\s+positives?|real)",
        q_low,
    )
    if flag_match:
        flagged = _parse_float(flag_match.group(1))
        true_flagged = _parse_float(flag_match.group(2))
        if flagged >= true_flagged and flagged > 0:
            tp = true_flagged
            fp = flagged - true_flagged

        surrounding = q_low[: flag_match.start()] + " " + q_low[flag_match.end() :]
        total_pos_match = re.search(
            r"(\d+(?:,\d{3})*)\s+(?:of\s+which\s+are\s+|actual\s+|total\s+)?(?:truly\s+)?"
            r"(?:fraudulent|positive\s+cases?)",
            surrounding,
        )
        if total_pos_match:
            total_pos = _parse_float(total_pos_match.group(1))
            if total_pos >= tp:
                fn = total_pos - tp
        elif "fraud" in q_low:
            # Ground total fraudulent cases ONLY when present in retrieved chunks.
            for item in retrieved_chunks:
                ref_match = re.search(
                    r"(\d+(?:[ ,]\d{3})*)\s+transactions?,\s*(\d+(?:,\d{3})*)\s+of\s+which\s+are\s+fraudulent",
                    item.chunk.text.lower(),
                )
                if ref_match:
                    total_tx = _parse_float(ref_match.group(1))
                    total_pos = _parse_float(ref_match.group(2))
                    if total_pos >= tp:
                        fn = total_pos - tp
                        if total_tx >= (tp + fp + fn):
                            tn = total_tx - tp - fp - fn
                    break

    if tp is None and tn is None:
        return None

    requested: list[str] = []
    for name in ("precision", "recall", "f1", "accuracy", "specificity"):
        if name in q_low:
            requested.append(name)
    if not requested:
        requested = ["precision", "recall", "f1", "accuracy", "specificity"]

    results: dict[str, float] = {}
    steps: list[str] = []
    first_expr = ""
    params: dict[str, float] = {}
    if tp is not None:
        params["tp"] = tp
    if fp is not None:
        params["fp"] = fp
    if fn is not None:
        params["fn"] = fn
    if tn is not None:
        params["tn"] = tn

    precision_val: float | None = None
    recall_val: float | None = None

    if tp is not None and fp is not None and (tp + fp) > 0:
        precision_val = safe_eval_expr("tp / (tp + fp)", {"tp": tp, "fp": fp})
        if "precision" in requested or "f1" in requested:
            steps.append(
                f"Precision = TP / (TP + FP) = {_format_number(tp)} / "
                f"({_format_number(tp)} + {_format_number(fp)}) = "
                f"{precision_val:.4f} ({precision_val * 100:.2f}%)"
            )
            if "precision" in requested:
                results["precision"] = precision_val
                first_expr = first_expr or "tp / (tp + fp)"

    if tp is not None and fn is not None and (tp + fn) > 0:
        recall_val = safe_eval_expr("tp / (tp + fn)", {"tp": tp, "fn": fn})
        if "recall" in requested or "f1" in requested:
            steps.append(
                f"Recall = TP / (TP + FN) = {_format_number(tp)} / "
                f"({_format_number(tp)} + {_format_number(fn)}) = "
                f"{recall_val:.4f} ({recall_val * 100:.2f}%)"
            )
            if "recall" in requested:
                results["recall"] = recall_val
                first_expr = first_expr or "tp / (tp + fn)"

    if (
        "f1" in requested
        and precision_val is not None
        and recall_val is not None
        and (precision_val + recall_val) > 0
    ):
        f1_val = safe_eval_expr(
            "2 * precision * recall / (precision + recall)",
            {"precision": precision_val, "recall": recall_val},
        )
        steps.append(
            f"F1 = 2 * P * R / (P + R) = 2 * {precision_val:.4f} * {recall_val:.4f} / "
            f"({precision_val:.4f} + {recall_val:.4f}) = {f1_val:.4f} ({f1_val * 100:.2f}%)"
        )
        results["f1"] = f1_val
        first_expr = first_expr or "2 * precision * recall / (precision + recall)"

    if (
        "accuracy" in requested
        and tp is not None
        and tn is not None
        and fp is not None
        and fn is not None
        and (tp + tn + fp + fn) > 0
    ):
        acc_val = safe_eval_expr(
            "(tp + tn) / (tp + tn + fp + fn)",
            {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        )
        steps.append(
            f"Accuracy = (TP + TN) / (TP + TN + FP + FN) = "
            f"({_format_number(tp)} + {_format_number(tn)}) / "
            f"{_format_number(tp + tn + fp + fn)} = {acc_val:.4f} ({acc_val * 100:.2f}%)"
        )
        results["accuracy"] = acc_val
        first_expr = first_expr or "(tp + tn) / (tp + tn + fp + fn)"

    if (
        "specificity" in requested
        and tn is not None
        and fp is not None
        and (tn + fp) > 0
    ):
        spec_val = safe_eval_expr("tn / (tn + fp)", {"tn": tn, "fp": fp})
        steps.append(
            f"Specificity = TN / (TN + FP) = {_format_number(tn)} / "
            f"({_format_number(tn)} + {_format_number(fp)}) = "
            f"{spec_val:.4f} ({spec_val * 100:.2f}%)"
        )
        results["specificity"] = spec_val
        first_expr = first_expr or "tn / (tn + fp)"

    if not results:
        return None

    formatted_parts = [
        f"{name} = {val:.4f} ({val * 100:.2f}%)" for name, val in results.items()
    ]
    primary_value = next(iter(results.values()))
    return _build_computation(
        chunk=chunk,
        formula_name="Classification Metrics from Confusion Matrix (Table 5.3.2)",
        formula_display=(
            "precision = TP / (TP + FP); recall = TP / (TP + FN); "
            "F1 = 2 * P * R / (P + R); accuracy = (TP + TN) / all; "
            "specificity = TN / (TN + FP)"
        ),
        expression_evaluated=first_expr,
        parameters=params,
        numeric_result=primary_value,
        formatted_result="; ".join(formatted_parts),
        steps=steps,
    )


def _compute_distance(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate Euclidean and Manhattan distance between two points (Table 6.1.1)."""

    def _is_distance_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return (
            "euclidean" in text_low
            or "manhattan" in text_low
            or "6.1.1" in text_low
            or "straight-line distance" in text_low
        )

    chunk = _find_grounding_chunk(retrieved_chunks, _is_distance_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    if not any(tok in q_low for tok in ("distance", "euclidean", "manhattan")):
        return None

    vec_matches = re.findall(
        r"[\(\[]\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)\s*[\)\]]",
        q_low,
    )
    if len(vec_matches) != 2:
        return None

    vec_a = [_parse_float(tok) for tok in vec_matches[0].split(",")]
    vec_b = [_parse_float(tok) for tok in vec_matches[1].split(",")]
    if len(vec_a) != len(vec_b) or not vec_a:
        return None

    variables: dict[str, float] = {}
    for idx, (val_a, val_b) in enumerate(zip(vec_a, vec_b)):
        variables[f"a{idx}"] = val_a
        variables[f"b{idx}"] = val_b

    wants_euclidean = "euclidean" in q_low or "manhattan" not in q_low
    wants_manhattan = "manhattan" in q_low

    steps: list[str] = []
    formatted_parts: list[str] = []
    primary_value: float | None = None
    primary_expr = ""

    if wants_euclidean:
        sq_terms = " + ".join(f"(a{i} - b{i}) ** 2" for i in range(len(vec_a)))
        euc_expr = f"sqrt({sq_terms})"
        euc_val = safe_eval_expr(euc_expr, variables)
        steps.append(
            "Euclidean distance (Table 6.1.1): sqrt(sum((a_i - b_i)^2)) = "
            + f"{_format_number(euc_val)}"
        )
        formatted_parts.append(f"Euclidean = {_format_number(euc_val)}")
        primary_value = euc_val
        primary_expr = euc_expr

    if wants_manhattan:
        abs_terms = " + ".join(f"abs(a{i} - b{i})" for i in range(len(vec_a)))
        man_val = safe_eval_expr(abs_terms, variables)
        steps.append(
            "Manhattan distance (Table 6.1.1): sum(|a_i - b_i|) = "
            + f"{_format_number(man_val)}"
        )
        formatted_parts.append(f"Manhattan = {_format_number(man_val)}")
        if primary_value is None:
            primary_value = man_val
            primary_expr = abs_terms

    assert primary_value is not None
    return _build_computation(
        chunk=chunk,
        formula_name="Distance Metrics (Table 6.1.1)",
        formula_display="Euclidean = sqrt(sum((a_i - b_i)^2)); Manhattan = sum(|a_i - b_i|)",
        expression_evaluated=primary_expr,
        parameters=variables,
        numeric_result=primary_value,
        formatted_result="; ".join(formatted_parts),
        steps=steps,
    )


def _compute_impurity(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate decision tree entropy and Gini impurity (Section 7.1)."""

    def _is_impurity_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return (
            "entropy" in text_low
            or "gini" in text_low
            or "impurity" in text_low
            or "7.1.2" in text_low
        )

    chunk = _find_grounding_chunk(retrieved_chunks, _is_impurity_chunk)
    if chunk is None:
        return None

    q_low = question.lower().replace("\u2212", "-")
    if not any(tok in q_low for tok in ("entropy", "gini", "impurity")):
        return None

    cleaned = _SECTION_REF_STRIP_PATTERN.sub("", q_low)
    probs: list[float] = []

    # 1) Explicit vector of proportions or counts: [0.2, 0.8] or (3, 7).
    vec_match = re.search(
        r"[\[\(]\s*(\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)+)\s*[\]\)]",
        cleaned,
    )
    if vec_match:
        raw_vals = [_parse_float(tok) for tok in vec_match.group(1).split(",")]
        total = sum(raw_vals)
        if total > 0 and all(v >= 0 for v in raw_vals):
            probs = [v / total for v in raw_vals]

    # 2) Explicit percentages such as "60% and 40%".
    if not probs:
        pct_vals = re.findall(r"(\d+(?:\.\d+)?)\s*%", cleaned)
        if len(pct_vals) == 1:
            p_one = _parse_float(pct_vals[0]) / 100.0
            if 0.0 <= p_one <= 1.0:
                probs = [p_one, 1.0 - p_one]
        elif len(pct_vals) >= 2:
            raw_pcts = [_parse_float(tok) for tok in pct_vals]
            total_pct = sum(raw_pcts)
            if total_pct > 0 and abs(total_pct - 100.0) <= 1.0:
                probs = [v / total_pct for v in raw_pcts]

    # 3) Multi-class unbracketed list after proportions/probabilities/counts/distribution.
    if not probs:
        list_anchor = re.search(
            r"\b(?:proportions|probabilities|distribution|counts|classes)\b(.*)$",
            cleaned,
        )
        if list_anchor:
            raw_list = re.findall(r"\d+(?:\.\d+)?", list_anchor.group(1))
            if len(raw_list) >= 2:
                vals = [_parse_float(tok) for tok in raw_list]
                total = sum(vals)
                if total > 0 and all(v >= 0 for v in vals):
                    probs = [v / total for v in vals]

    # 4) Explicit single binary probability p = 0.25 or proportion 0.3.
    if not probs:
        single_p = re.search(
            r"(?:\bp\b|proportion(?:\s+of\s+class\s*\d+)?)\s*(?:=|is|of|:)?\s*(0(?:\.\d+)?|1(?:\.0+)?)",
            cleaned,
        )
        if single_p:
            p_one = _parse_float(single_p.group(1))
            if 0.0 <= p_one <= 1.0:
                probs = [p_one, 1.0 - p_one]

    # 5) Class counts such as "4 positive and 6 negative" or "3 and 7".
    if not probs:
        count_pair = re.search(
            r"(\d+(?:\.\d+)?)\s+(?:positive|class\s*\w+|examples?|samples?|items?)?"
            r"\s*(?:and|,|/)\s*(\d+(?:\.\d+)?)",
            cleaned,
        )
        if count_pair:
            val_a = _parse_float(count_pair.group(1))
            val_b = _parse_float(count_pair.group(2))
            if val_a >= 0 and val_b >= 0 and (val_a + val_b) > 0:
                total = val_a + val_b
                probs = [val_a / total, val_b / total]

    if not probs:
        return None

    variables = {f"p{i}": p for i, p in enumerate(probs)}
    wants_entropy = "entropy" in q_low or "gini" not in q_low
    wants_gini = "gini" in q_low or ("impurity" in q_low and "entropy" not in q_low)

    steps: list[str] = [
        "Class proportions: " + ", ".join(f"p_{i + 1} = {p:.4f}" for i, p in enumerate(probs))
    ]
    formatted_parts: list[str] = []
    primary_value: float | None = None
    primary_expr = ""

    if wants_entropy:
        nonzero_terms = [f"p{i} * log2(p{i})" for i, p in enumerate(probs) if p > 0.0]
        if nonzero_terms:
            ent_expr = f"-({' + '.join(nonzero_terms)})"
            ent_val = safe_eval_expr(ent_expr, variables)
        else:
            ent_expr = "0"
            ent_val = 0.0
        steps.append(f"Entropy = -sum(p * log2(p)) = {ent_val:.4f} bits")
        formatted_parts.append(f"Entropy = {ent_val:.4f} bits")
        primary_value = ent_val
        primary_expr = ent_expr

    if wants_gini:
        sq_terms = " + ".join(f"p{i} ** 2" for i in range(len(probs)))
        gini_expr = f"1 - ({sq_terms})"
        gini_val = safe_eval_expr(gini_expr, variables)
        steps.append(f"Gini index = 1 - sum(p^2) = {gini_val:.4f}")
        formatted_parts.append(f"Gini = {gini_val:.4f}")
        if primary_value is None:
            primary_value = gini_val
            primary_expr = gini_expr

    assert primary_value is not None
    return _build_computation(
        chunk=chunk,
        formula_name="Decision Tree Impurity (Section 7.1)",
        formula_display="Entropy = -sum(p * log2(p)); Gini = 1 - sum(p^2)",
        expression_evaluated=primary_expr,
        parameters=variables,
        numeric_result=primary_value,
        formatted_result="; ".join(formatted_parts),
        steps=steps,
    )


def _compute_univariate_linear_or_residual(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate univariate linear model (Eq. 3.1.1), Figure 3.2.1 line, or residual."""
    q_low = question.lower().replace("\u2212", "-")

    # 1) Figure 3.2.1 fitted line: y_hat = 1.91 * x + 3.43.
    fig_chunk = _find_grounding_chunk(
        retrieved_chunks,
        lambda c: "1.91" in c.text and "3.43" in c.text,
    )
    if fig_chunk is not None and (
        "3.2.1" in q_low or "1.91" in q_low or "fitted line" in q_low
    ):
        x_match = re.search(
            r"(?:\bfeature\s+x\b|\bx\b)\s*(?:=|is|of|:)\s*(-?\d+(?:\.\d+)?)",
            q_low,
        )
        if x_match:
            x_val = _parse_float(x_match.group(1))
            expr = "1.91 * x + 3.43"
            y_hat = safe_eval_expr(expr, {"x": x_val})
            steps = [
                "Fitted line (Figure 3.2.1): y_hat = 1.91 * x + 3.43",
                f"Substitute x = {_format_number(x_val)}: 1.91 * {_format_number(x_val)} + 3.43 = {_format_number(y_hat)}",
            ]
            return _build_computation(
                chunk=fig_chunk,
                formula_name="Least-Squares Fitted Line (Figure 3.2.1)",
                formula_display="y_hat = 1.91 * x + 3.43",
                expression_evaluated=expr,
                parameters={"x": x_val},
                numeric_result=y_hat,
                formatted_result=_format_number(y_hat),
                steps=steps,
            )

    # 2) General univariate linear model: intercept + weight * feature.
    lin_chunk = _find_grounding_chunk(
        retrieved_chunks,
        lambda c: (
            "intercept" in c.text.lower()
            and ("weight" in c.text.lower() or "3.1.1" in c.text.lower())
        ),
    )
    if lin_chunk is not None:
        b_match = re.search(
            r"\b(?:intercept|bias)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
            q_low,
        )
        w_match = re.search(
            r"\b(?:weight|slope|coefficient)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
            q_low,
        )
        x_match = re.search(
            r"\b(?:feature(?:\s+value)?(?:\s+x)?|x)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
            q_low,
        )
        if b_match and w_match and x_match:
            intercept = _parse_float(b_match.group(1))
            weight = _parse_float(w_match.group(1))
            feature = _parse_float(x_match.group(1))
            expr = "intercept + weight * feature"
            pred = safe_eval_expr(
                expr,
                {"intercept": intercept, "weight": weight, "feature": feature},
            )
            steps = [
                "Linear model (Eq. 3.1.1): predicted_value = intercept + weight * feature",
                (
                    f"Substitute values: {_format_number(intercept)} + "
                    f"{_format_number(weight)} * {_format_number(feature)} = "
                    f"{_format_number(pred)}"
                ),
            ]
            return _build_computation(
                chunk=lin_chunk,
                formula_name="Univariate Linear Model (Eq. 3.1.1)",
                formula_display="predicted_value = intercept + weight * feature",
                expression_evaluated=expr,
                parameters={"intercept": intercept, "weight": weight, "feature": feature},
                numeric_result=pred,
                formatted_result=_format_number(pred),
                steps=steps,
            )

    # 3) Direct residual: actual - predicted.
    if "residual" in q_low:
        res_chunk = _find_grounding_chunk(
            retrieved_chunks,
            lambda c: "residual" in c.text.lower(),
        )
        if res_chunk is not None:
            actual_match = re.search(
                r"\b(?:actual|true\s+target|true\s+value|observed|sold\s+for)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
                q_low,
            )
            pred_match = re.search(
                r"\b(?:predicted(?:\s+value)?|prediction)\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)",
                q_low,
            )
            if actual_match and pred_match:
                actual = _parse_float(actual_match.group(1))
                predicted = _parse_float(pred_match.group(1))
                expr = "actual - predicted"
                residual = safe_eval_expr(expr, {"actual": actual, "predicted": predicted})
                sign = "+" if residual > 0 else ""
                steps = [
                    "Residual definition: residual = true_target - predicted_value",
                    f"Compute: {_format_number(actual)} - {_format_number(predicted)} = {sign}{_format_number(residual)}",
                ]
                return _build_computation(
                    chunk=res_chunk,
                    formula_name="Regression Residual",
                    formula_display="residual = true_target - predicted_value",
                    expression_evaluated=expr,
                    parameters={"actual": actual, "predicted": predicted},
                    numeric_result=residual,
                    formatted_result=f"{sign}{_format_number(residual)}",
                    steps=steps,
                )

    return None


def _extract_number_series(segment: str) -> list[float]:
    """Extract a contiguous numeric series separated by commas, semicolons, or 'and'."""
    series_match = re.search(
        r"(-?\d+(?:\.\d+)?(?:\s*(?:,|;|and|&)\s*(?:and\s+)?-?\d+(?:\.\d+)?)+)",
        segment,
        re.IGNORECASE,
    )
    if not series_match:
        return []
    return [_parse_float(tok) for tok in _NUMBER_PATTERN.findall(series_match.group(1))]


def _compute_regression_metrics(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> MathComputation | None:
    """Evaluate MSE, RMSE, and MAE from residual or paired prediction vectors (Section 3.6)."""
    q_low = question.lower().replace("\u2212", "-")
    wants_mse = bool(re.search(r"\bmse\b|(?<!root\s)mean\s+squared\s+error", q_low))
    wants_rmse = bool(re.search(r"\brmse\b|root\s+mean\s+squared\s+error", q_low))
    wants_mae = bool(re.search(r"\bmae\b|mean\s+absolute\s+error", q_low))
    if not (wants_mse or wants_rmse or wants_mae):
        return None

    def _is_regression_metric_chunk(chunk: ChunkRecord) -> bool:
        text_low = chunk.text.lower()
        return any(
            tok in text_low
            for tok in (
                "mean squared error",
                "root mean squared error",
                "mean absolute error",
                "rmse",
                "mae",
                "mse",
            )
        )

    def _is_preferred_section_chunk(chunk: ChunkRecord) -> bool:
        return "3.6" in chunk.section and _is_regression_metric_chunk(chunk)

    chunk = _find_grounding_chunk(retrieved_chunks, _is_preferred_section_chunk)
    if chunk is None:
        chunk = _find_grounding_chunk(retrieved_chunks, _is_regression_metric_chunk)
    if chunk is None:
        return None

    cleaned = _SECTION_REF_STRIP_PATTERN.sub("", q_low)
    residuals: list[float] = []
    actuals: list[float] = []
    preds: list[float] = []

    # Case 1: Paired actual and predicted bracketed vectors (e.g. y = [10, 20], y_hat = [12, 18]).
    vec_matches = re.findall(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)\s*[\]\)]",
        cleaned,
    )
    has_actual_pred_cues = (
        any(tok in cleaned for tok in ("actual", "true", "observed", "target", "y =", "y="))
        and any(tok in cleaned for tok in ("predict", "y_hat", "yhat"))
    )
    if len(vec_matches) == 2 and has_actual_pred_cues:
        actuals = [_parse_float(tok) for tok in vec_matches[0].split(",")]
        preds = [_parse_float(tok) for tok in vec_matches[1].split(",")]
        if len(actuals) == len(preds) and 2 <= len(actuals) <= 50:
            residuals = [
                safe_eval_expr("actual - pred", {"actual": a_val, "pred": p_val})
                for a_val, p_val in zip(actuals, preds)
            ]

    # Case 2: Residual vector after 'residuals'/'errors' or inside a single bracketed list.
    if not residuals and any(tok in cleaned for tok in ("residual", "error")):
        if len(vec_matches) == 1:
            candidate = [_parse_float(tok) for tok in vec_matches[0].split(",")]
            if 2 <= len(candidate) <= 50:
                residuals = candidate
        else:
            anchor = re.search(
                r"\b(?:residuals?|prediction\s+errors?)\b\s*(?:[:=]|are|of|is|as)?\s*(.*)$",
                cleaned,
                re.IGNORECASE,
            )
            if anchor:
                candidate = _extract_number_series(anchor.group(1))
                if 2 <= len(candidate) <= 50:
                    residuals = candidate
            if not residuals:
                colon_anchor = re.search(r":\s*(.*)$", cleaned)
                if colon_anchor:
                    candidate = _extract_number_series(colon_anchor.group(1))
                    if 2 <= len(candidate) <= 50:
                        residuals = candidate

    if len(residuals) < 2:
        return None

    n = len(residuals)
    variables: dict[str, float] = {f"r{i}": val for i, val in enumerate(residuals)}
    variables["n"] = float(n)

    steps: list[str] = []
    if actuals and preds:
        steps.append(
            "Residuals (y_i - y_hat_i): "
            + ", ".join(
                f"{_format_number(a)} - {_format_number(p)} = {_format_number(r)}"
                for a, p, r in zip(actuals, preds, residuals)
            )
        )
    else:
        steps.append(
            f"Residuals (n = {n}): ["
            + ", ".join(_format_number(r) for r in residuals)
            + "]"
        )

    formatted_parts: list[str] = []
    primary_value: float | None = None
    primary_expr = ""
    mse_val: float | None = None

    if wants_mse or wants_rmse:
        sq_terms = " + ".join(f"(r{i} ** 2)" for i in range(n))
        mse_expr = f"({sq_terms}) / n"
        mse_val = safe_eval_expr(mse_expr, variables)
        verify_expr_with_sympy(mse_expr, variables, expected=mse_val)

        sq_vals = [safe_eval_expr(f"r{i} ** 2", variables) for i in range(n)]
        sum_sq = safe_eval_expr(sq_terms, variables)
        sq_step_terms = ", ".join(
            f"({_format_number(r)})^2 = {_format_number(sq)}"
            if r < 0
            else f"{_format_number(r)}^2 = {_format_number(sq)}"
            for r, sq in zip(residuals, sq_vals)
        )
        steps.append(f"Squared residuals: {sq_step_terms}; sum = {_format_number(sum_sq)}")
        steps.append(f"MSE = (1 / {n}) * {_format_number(sum_sq)} = {_format_number(mse_val)}")
        if wants_mse:
            formatted_parts.append(f"MSE = {_format_number(mse_val)}")
            primary_value = mse_val
            primary_expr = mse_expr

    if wants_rmse and mse_val is not None:
        sq_terms = " + ".join(f"(r{i} ** 2)" for i in range(n))
        rmse_expr = f"sqrt(({sq_terms}) / n)"
        rmse_val = safe_eval_expr(rmse_expr, variables)
        verify_expr_with_sympy(rmse_expr, variables, expected=rmse_val)
        steps.append(
            f"RMSE = sqrt(MSE) = sqrt({_format_number(mse_val)}) = {_format_number(rmse_val)}"
        )
        formatted_parts.append(f"RMSE = {_format_number(rmse_val)}")
        if primary_value is None:
            primary_value = rmse_val
            primary_expr = rmse_expr

    if wants_mae:
        abs_terms = " + ".join(f"abs(r{i})" for i in range(n))
        mae_expr = f"({abs_terms}) / n"
        mae_val = safe_eval_expr(mae_expr, variables)
        verify_expr_with_sympy(mae_expr, variables, expected=mae_val)

        abs_vals = [safe_eval_expr(f"abs(r{i})", variables) for i in range(n)]
        sum_abs = safe_eval_expr(abs_terms, variables)
        steps.append(
            "Absolute residuals: "
            + ", ".join(f"|{_format_number(r)}| = {_format_number(av)}" for r, av in zip(residuals, abs_vals))
            + f"; sum = {_format_number(sum_abs)}"
        )
        steps.append(f"MAE = (1 / {n}) * {_format_number(sum_abs)} = {_format_number(mae_val)}")
        formatted_parts.append(f"MAE = {_format_number(mae_val)}")
        if primary_value is None:
            primary_value = mae_val
            primary_expr = mae_expr

    assert primary_value is not None
    return _build_computation(
        chunk=chunk,
        formula_name="Regression Quality Metrics (Section 3.6)",
        formula_display=(
            "MSE = (1 / n) * sum((y_i - y_hat_i)^2); "
            "RMSE = sqrt(MSE); "
            "MAE = (1 / n) * sum(|y_i - y_hat_i|)"
        ),
        expression_evaluated=primary_expr,
        parameters=variables,
        numeric_result=primary_value,
        formatted_result="; ".join(formatted_parts),
        steps=steps,
    )


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw LLM output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _constants_are_grounded(
    expression: str,
    chunk_text: str,
    question: str,
) -> bool:
    """Verify non-trivial numeric constants in an LLM expression appear in context."""
    try:
        parsed = ast.parse(_normalize_expression(expression), mode="eval")
    except SyntaxError:
        return False

    combined = f"{chunk_text}\n{question}".replace("\u2212", "-")
    for node in ast.walk(parsed):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = abs(float(node.value))
            if val in _TRIVIAL_CONSTANTS:
                continue
            formatted = _format_number(val)
            if formatted not in combined and str(node.value) not in combined:
                return False
    return True


def _compute_via_llm_fallback(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    llm_client: LLMClient,
) -> MathComputation | None:
    """Ask the language model for a JSON formula specification and evaluate via AST."""
    excerpts = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        label_part = f" | {chunk.label}" if chunk.label else ""
        excerpts.append(
            f"[{idx}] ({chunk.section} | page {chunk.page} | {chunk.type}{label_part})\n"
            f"{chunk.text}"
        )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Book Excerpts:\n" + "\n\n".join(excerpts)
    )
    try:
        generation = llm_client.generate(
            system_prompt=_FALLBACK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=260,
            temperature=0.0,
        )
    except LLMError:
        return None

    payload = _parse_json_object(generation.text)
    if not payload or not payload.get("can_compute"):
        return None

    expression = str(payload.get("expression") or "").strip()
    raw_vars = payload.get("variables")
    raw_idx = payload.get("source_chunk_index")
    if not expression or not isinstance(raw_vars, dict) or not isinstance(raw_idx, int):
        return None
    if raw_idx < 1 or raw_idx > len(retrieved_chunks):
        return None

    source_chunk = retrieved_chunks[raw_idx - 1].chunk
    if not _constants_are_grounded(expression, source_chunk.text, question):
        return None

    try:
        variables: dict[str, float] = {
            str(k): _validate_finite_real(v, f"variable {k}")
            for k, v in raw_vars.items()
        }
        numeric_result = safe_eval_expr(expression, variables)
    except ValueError:
        return None

    verify_expr_with_sympy(expression, variables, expected=numeric_result)

    formula_name = str(payload.get("formula_name") or "Book Formula Calculation").strip()
    formula_display = str(payload.get("formula_display") or expression).strip()
    unit = str(payload.get("unit") or "").strip()
    formatted_num = _format_number(numeric_result)
    formatted_result = f"{formatted_num} {unit}".strip() if unit else formatted_num
    var_summary = ", ".join(
        f"{name} = {_format_number(val)}" for name, val in variables.items()
    )
    steps = [
        f"Formula: {formula_display}",
        f"Evaluate {expression} with {var_summary} = {formatted_result}",
    ]
    return _build_computation(
        chunk=source_chunk,
        formula_name=formula_name,
        formula_display=formula_display,
        expression_evaluated=expression,
        parameters=variables,
        numeric_result=numeric_result,
        formatted_result=formatted_result,
        steps=steps,
    )


def detect_and_compute(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    llm_client: LLMClient | None = None,
) -> MathComputation:
    """Detect numerical questions grounded in retrieved chunks and compute via Python AST."""
    if not question.strip() or not retrieved_chunks:
        return MathComputation(is_calculation=False)

    detectors: tuple[
        Callable[[str, list[RetrievedChunk]], MathComputation | None],
        ...,
    ] = (
        _compute_house_price,
        _compute_gradient_descent,
        _compute_bayes,
        _compute_softmax,
        _compute_sigmoid_or_odds,
        _compute_confusion_metrics,
        _compute_distance,
        _compute_impurity,
        _compute_regression_metrics,
        _compute_univariate_linear_or_residual,
    )

    for detector in detectors:
        result = detector(question, retrieved_chunks)
        if result is not None and result.is_calculation:
            return result

    if llm_client is not None and _looks_like_calculation(question):
        fallback_result = _compute_via_llm_fallback(question, retrieved_chunks, llm_client)
        if fallback_result is not None and fallback_result.is_calculation:
            return fallback_result

    return MathComputation(is_calculation=False)
