"""
Verifier for the Game of 48 (5-card variant).

Rules:
  - The model receives five integers drawn from a standard deck (values 1-13).
  - It must produce an arithmetic expression using +, -, *, / and parentheses.
  - All five numbers must appear in the expression exactly once.
  - The expression must evaluate to exactly 48.

Design notes:
  - Uses Python's `ast` module instead of raw eval() for safety.
  - Number-used check walks the AST rather than regex so parentheses/negation
    can't fool it.
  - Unary minus is treated as an operator applied to a number: "-3" counts as
    using the card whose value is 3.
  - Float tolerance handles intermediate rounding in division chains.
"""

import ast
import math
from typing import Optional

TARGET = 48
N_CARDS = 5
_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Number extraction
# ---------------------------------------------------------------------------

def _extract_numbers(node: ast.expr) -> list[float]:
    """
    Walk the AST and collect every numeric literal.
    UnaryOp(USub, Constant(3)) — the model wrote "-3" — counts as using 3.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return [float(node.value)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _extract_numbers(node.operand)
    if isinstance(node, ast.BinOp):
        return _extract_numbers(node.left) + _extract_numbers(node.right)
    return []


# ---------------------------------------------------------------------------
# Safe arithmetic evaluator — only allows +, -, *, /, unary ±
# ---------------------------------------------------------------------------

def _safe_eval(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        # Reject constants like Ellipsis/None/strings cleanly.
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Non-numeric constant: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        left  = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < _TOLERANCE:
                raise ZeroDivisionError("division by zero")
            return left / right
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


# ---------------------------------------------------------------------------
# Answer extraction  (mirrors extract_boxed from tinker_cookbook)
# ---------------------------------------------------------------------------

def extract_game48_answer(response: str) -> str:
    """Extract the final arithmetic expression from a model response.

    Looks for the last line that starts with 'Answer:' (case-insensitive) and
    returns the expression that follows.  If no such line exists the full
    response is returned as-is, so the function is backwards-compatible with
    direct expression strings (e.g. in smoke tests).
    """
    for line in reversed(response.splitlines()):
        stripped = line.strip()
        if stripped.lower().startswith("answer:"):
            return stripped[len("answer:"):].strip()
    return response.strip()


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

def verify_game48(expression: str, numbers: list[int]) -> bool:
    """
    Returns True iff the expression:
      1. Parses as valid arithmetic (no function calls, no variables).
      2. Uses each of the five input numbers exactly once.
      3. Evaluates to exactly 48 (within floating-point tolerance).

    Args:
        expression: The model's raw output string, e.g. "(3 + 5) * (8 - 2) + 4"
        numbers:    The five card values given to the model, e.g. [3, 5, 8, 2, 4]
    """
    expression = expression.strip()
    if not expression:
        return False

    # 1. Parse
    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError:
        return False

    # 2. Check that the multiset of literals matches the input cards exactly
    used = _extract_numbers(tree.body)
    if sorted(used) != sorted(float(n) for n in numbers):
        return False

    # 3. Evaluate and check target
    try:
        result = _safe_eval(tree.body)
    except (ZeroDivisionError, ValueError, TypeError, RecursionError):
        return False

    return math.isclose(result, TARGET, abs_tol=_TOLERANCE)


# ---------------------------------------------------------------------------
# Offline solvability checks (used by the dataset generator)
# ---------------------------------------------------------------------------

def _combine(a: float, b: float) -> list[float]:
    """All values reachable by applying one binary op to (a, b)."""
    results = [a + b, a - b, b - a, a * b]
    if abs(b) > _TOLERANCE:
        results.append(a / b)
    if abs(a) > _TOLERANCE:
        results.append(b / a)
    return results


def _can_reach(numbers: list[float], target: float) -> bool:
    """
    Returns True if any expression using all numbers (each exactly once)
    with +,-,*,/ and any parenthesisation evaluates to target.
    Fast path: no string tracking, used by is_solvable.
    """
    n = len(numbers)
    if n == 1:
        return math.isclose(numbers[0], target, abs_tol=_TOLERANCE)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rest = [numbers[k] for k in range(n) if k != i and k != j]
            for combined in _combine(numbers[i], numbers[j]):
                if _can_reach([combined] + rest, target):
                    return True
    return False


def is_solvable(numbers: list[int]) -> bool:
    """Returns True if the given N_CARDS numbers can be combined to reach TARGET."""
    return _can_reach([float(n) for n in numbers], float(TARGET))


# ---------------------------------------------------------------------------
# Distinct-solution counter (used by prepare_game48.py --min_solutions)
# ---------------------------------------------------------------------------

# Operator pairs: (result_value, expression_string) for combining a and b.
def _op_combos(a_val: float, a_str: str, b_val: float, b_str: str) -> list[tuple[float, str]]:
    combos = [
        (a_val + b_val, f"({a_str}+{b_str})"),
        (a_val - b_val, f"({a_str}-{b_str})"),
        (b_val - a_val, f"({b_str}-{a_str})"),
        (a_val * b_val, f"({a_str}*{b_str})"),
    ]
    if abs(b_val) > _TOLERANCE:
        combos.append((a_val / b_val, f"({a_str}/{b_str})"))
    if abs(a_val) > _TOLERANCE:
        combos.append((b_val / a_val, f"({b_str}/{a_str})"))
    return combos


def _collect_distinct(
    items: list[tuple[float, str]],
    target: float,
    found_forms: set,
    min_needed: int,
) -> None:
    """
    Recursive divide-and-conquer that populates `found_forms` with canonical
    AST tuples of valid expressions reaching `target`.  Returns early once
    `min_needed` distinct canonical forms have been found.

    Each element of `items` is (numeric_value, expression_string).
    Numbers start as (float(n), str(n)); after each combination step the two
    chosen items are replaced by a single (new_val, new_str) item.
    """
    if len(found_forms) >= min_needed:
        return

    if len(items) == 1:
        val, expr_str = items[0]
        if math.isclose(val, target, abs_tol=_TOLERANCE):
            # Import here to avoid a module-level circular import concern;
            # this path is only hit during offline dataset generation.
            from verl.div_src.diversity_metric import canonical_form
            form = canonical_form(expr_str)
            if form is not None:
                found_forms.add(form)
        return

    n = len(items)
    for i in range(n):
        if len(found_forms) >= min_needed:
            return
        for j in range(n):
            if i == j or len(found_forms) >= min_needed:
                continue
            rest = [items[k] for k in range(n) if k != i and k != j]
            a_val, a_str = items[i]
            b_val, b_str = items[j]
            for new_val, new_str in _op_combos(a_val, a_str, b_val, b_str):
                _collect_distinct([(new_val, new_str)] + rest, target, found_forms, min_needed)
                if len(found_forms) >= min_needed:
                    return


def has_min_solutions(numbers: list[int], min_solutions: int = 4) -> bool:
    """
    Returns True if the hand has at least `min_solutions` structurally distinct
    valid expressions, where "distinct" means different canonical AST forms
    (i.e. genuinely different operation structures, not just commutative
    reorderings).

    Uses early exit — stops searching as soon as min_solutions are found.

    Args:
        numbers:       The N_CARDS card values for this problem.
        min_solutions: Minimum number of distinct canonical solutions required.
    """
    if min_solutions <= 1:
        return is_solvable(numbers)          # fast path for the trivial case
    items = [(float(n), str(n)) for n in numbers]
    found_forms: set = set()
    _collect_distinct(items, float(TARGET), found_forms, min_solutions)
    return len(found_forms) >= min_solutions
