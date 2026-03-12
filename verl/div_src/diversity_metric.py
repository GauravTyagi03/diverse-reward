import ast
from typing import Optional

import numpy as np


def _flatten_assoc(op: str, children: list) -> list:
    """
    Flatten nested same-operator nodes so associativity is normalised:
        (a+b)+c  and  a+(b+c)  both become  [a, b, c]
    """
    result = []
    for child in children:
        if isinstance(child, tuple) and len(child) >= 2 and child[0] == op:
            result.extend(child[1:])
        else:
            result.append(child)
    return result


def _canonical(node: ast.expr) -> tuple:
    """
    Recursively build a canonical tuple representation of an arithmetic AST.

    Invariances applied:
      - Commutativity of + and *: children sorted by repr so (a+b) and (b+a)
        produce the same tuple.
      - Associativity of + and *: nested chains flattened so (a+b)+c and
        a+(b+c) produce the same flat tuple.

    Sub and Div are order-sensitive and are not normalised.
    Leaves are ('Num', value) so structurally identical trees with different
    card values are still considered different.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return ('Num', node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ('Neg', _canonical(node.operand))

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _canonical(node.operand)

    if isinstance(node, ast.BinOp):
        left  = _canonical(node.left)
        right = _canonical(node.right)
        op    = type(node.op).__name__   # 'Add', 'Sub', 'Mult', 'Div'

        if op in ('Add', 'Mult'):
            children = _flatten_assoc(op, [left, right])
            return (op, *sorted(children, key=repr))
        else:
            return (op, left, right)

    raise ValueError(f"Unsupported AST node type: {type(node).__name__}")


def canonical_form(expression: str) -> Optional[tuple]:
    """
    Parse an arithmetic expression and return its canonical tuple.
    Returns None if the expression cannot be parsed.

    Same canonical form  →  structurally identical (up to commutativity /
                             associativity of + and *).
    Different canonical form  →  genuinely different operation structure.

    Examples:
        canonical_form("(3+5)*4") == canonical_form("4*(5+3)")   # True
        canonical_form("(3+5)*4") == canonical_form("3+5*4")     # False
        canonical_form("1+(2+3)") == canonical_form("(1+2)+3")   # True
        canonical_form("8-3")     == canonical_form("3-8")       # False
    """
    try:
        tree = ast.parse(expression, mode='eval')
        return _canonical(tree.body)
    except Exception:
        return None


def calculate_symbolic_diversity_correct_only(
    group_rollouts: list[str],
    correctness_flags: list[float],
) -> list[float]:
    """
    Per-response structural uniqueness score, computed only over correct responses.

    - Incorrect response (correctness_flags[i] == 0): d_i = 0
    - Correct response with no other correct responses in group: d_i = 0
    - Correct response with other correct responses: d_i = fraction of those
      correct responses that have a DIFFERENT canonical form from o_i.

    This keeps the diversity gradient semantically meaningful throughout training:
    the signal is strongest when multiple correct solutions exist but share the
    same structure, which is exactly when we want to encourage exploration.
    Incorrect responses never pollute the diversity computation.

    Args:
        group_rollouts:    list of G decoded expression strings.
        correctness_flags: list of G floats (1.0 = correct, 0.0 = incorrect).

    Returns:
        list of G floats in [0, 1].
    """
    n = len(group_rollouts)
    forms = [canonical_form(e) for e in group_rollouts]

    correct_indices = [i for i in range(n) if correctness_flags[i] > 0]
    scores = [0.0] * n

    if len(correct_indices) < 2:
        return scores

    for i in correct_indices:
        if forms[i] is None:
            continue
        other_correct = [j for j in correct_indices if j != i]
        n_different = sum(1 for j in other_correct if forms[j] != forms[i])
        scores[i] = n_different / len(other_correct)

    return scores


def calculate_symbolic_diversity(group_rollouts: list[str]) -> list[float]:
    """
    Per-response structural uniqueness score in [0, 1].

    Score for response o_i = fraction of OTHER responses in the group that
    have a DIFFERENT canonical AST form from o_i.

        1.0  →  o_i's structure appears nowhere else in the group.
        0.0  →  every other response has the same canonical structure.

    Unparseable responses receive 0.0.

    Args:
        group_rollouts: list of G decoded expression strings for one prompt.

    Returns:
        list of G floats.
    """
    forms = [canonical_form(e) for e in group_rollouts]
    n = len(forms)
    scores = []
    for i in range(n):
        if forms[i] is None:
            scores.append(0.0)
            continue
        n_same = sum(1 for j in range(n) if j != i and forms[j] == forms[i])
        scores.append(1.0 - n_same / (n - 1))
    return scores
