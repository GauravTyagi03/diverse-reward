"""
Smoke tests for the Game of 48 reward and diversity logic.
No Tinker, no GPU required.

Run from repo root:
    PYTHONPATH=. python tests/test_smoke.py
"""

import sys
sys.path.insert(0, ".")

from deepscaler.rewards.game48_reward import verify_game48, is_solvable, has_min_solutions
from verl.div_src.diversity_metric import (
    canonical_form,
    calculate_symbolic_diversity,
    calculate_symbolic_diversity_correct_only,
)


def check(label, got, expected):
    status = "PASS" if got == expected else "FAIL"
    print(f"  [{status}] {label}: got {got!r}, expected {expected!r}")
    return got == expected


def test_verifier():
    print("\n=== verify_game48 ===")
    results = []

    # (8*6)+3-2-1 = 48, uses all five of [1,2,3,6,8] exactly once
    results.append(check(
        "valid expression",
        verify_game48("(8*6)+3-2-1", [1, 2, 3, 6, 8]),
        True,
    ))
    # Commuted order of numbers list — should still work
    results.append(check(
        "numbers list order irrelevant",
        verify_game48("(8*6)+3-2-1", [6, 1, 8, 3, 2]),
        True,
    ))
    # Uses only 4 numbers
    results.append(check(
        "only 4 numbers used (missing one)",
        verify_game48("8*6+3-2", [1, 2, 3, 6, 8]),
        False,
    ))
    # Number not in hand (uses 9, not in [1,2,3,6,8])
    results.append(check(
        "number not in hand",
        verify_game48("(8*6)+3-2+9", [1, 2, 3, 6, 8]),
        False,
    ))
    # Division by zero
    results.append(check(
        "division by zero",
        verify_game48("48/(1-1)+2+3+4", [1, 1, 2, 3, 4]),
        False,
    ))
    # Result is 47, not 48
    results.append(check(
        "result != 48",
        verify_game48("(8*6)+3-2-2", [2, 2, 3, 6, 8]),
        False,
    ))
    # Syntax error
    results.append(check(
        "syntax error",
        verify_game48("not an expression", [1, 2, 3, 4, 5]),
        False,
    ))
    # Empty string
    results.append(check(
        "empty string",
        verify_game48("", [1, 2, 3, 4, 5]),
        False,
    ))
    # Duplicate number used twice (hand has one 3, expression uses two)
    results.append(check(
        "number used twice",
        verify_game48("3+3+6*8-1", [1, 3, 6, 8, 7]),
        False,
    ))
    return results


def test_solvability():
    print("\n=== is_solvable ===")
    results = []
    results.append(check("solvable hand [1,2,3,6,8]", is_solvable([1, 2, 3, 6, 8]), True))
    results.append(check("solvable hand [2,3,4,5,6]", is_solvable([2, 3, 4, 5, 6]), True))
    # 1,1,1,1,1 — max reachable is 5, can't reach 48
    results.append(check("unsolvable hand [1,1,1,1,1]", is_solvable([1, 1, 1, 1, 1]), False))
    return results


def test_canonical_form():
    print("\n=== canonical_form ===")
    results = []

    # Commutativity: (3+5)*4 == 4*(5+3)
    results.append(check(
        "commutativity of *",
        canonical_form("(3+5)*4") == canonical_form("4*(5+3)"),
        True,
    ))
    # Commutativity of +
    results.append(check(
        "commutativity of +",
        canonical_form("3+5") == canonical_form("5+3"),
        True,
    ))
    # Associativity: (1+2)+3 == 1+(2+3) == 1+2+3
    results.append(check(
        "associativity of +",
        canonical_form("(1+2)+3") == canonical_form("1+(2+3)"),
        True,
    ))
    # Different structure
    results.append(check(
        "different structure (3+5)*4 vs 3+5*4",
        canonical_form("(3+5)*4") == canonical_form("3+5*4"),
        False,
    ))
    # Sub is order-sensitive
    results.append(check(
        "subtraction order matters",
        canonical_form("8-3") == canonical_form("3-8"),
        False,
    ))
    # Div is order-sensitive
    results.append(check(
        "division order matters",
        canonical_form("8/4") == canonical_form("4/8"),
        False,
    ))
    # Unparseable returns None
    results.append(check(
        "unparseable returns None",
        canonical_form("hello world"),
        None,
    ))
    return results


def test_symbolic_diversity():
    print("\n=== calculate_symbolic_diversity ===")
    results = []

    # Group where exprs 0, 1, 3 share structure; expr 2 is unique
    group = [
        "(3+5)*4+6-2",   # canonical form A
        "4*(5+3)+6-2",   # same as A (commuted)
        "3+5*4+6-2",     # canonical form B (different structure)
        "(3+5)*4+6-2",   # same as A (identical)
    ]
    scores = calculate_symbolic_diversity(group)
    # 3 out of 4 share form A → score for A members = 1 - 2/3 = 0.333
    # form B is unique → score = 1.0
    results.append(check(
        "shared structure score",
        round(scores[0], 3),
        0.333,
    ))
    results.append(check(
        "unique structure score",
        round(scores[2], 3),
        1.0,
    ))

    # All identical → all scores 0.0
    same = ["1+2+3+4+5"] * 4
    scores_same = calculate_symbolic_diversity(same)
    results.append(check(
        "all identical → all 0.0",
        all(s == 0.0 for s in scores_same),
        True,
    ))

    # All unique
    unique = ["1+2+3+4+5", "(1+2)*3+4+5", "1*2+3+4+5", "1+2+3*(4+5)"]
    scores_unique = calculate_symbolic_diversity(unique)
    results.append(check(
        "all unique → all 1.0",
        all(s == 1.0 for s in scores_unique),
        True,
    ))
    return results


def test_min_solutions():
    print("\n=== has_min_solutions ===")
    results = []

    # A rich hand should have many distinct solution structures
    results.append(check(
        "rich hand [1,2,3,6,8] has >= 1 solution",
        has_min_solutions([1, 2, 3, 6, 8], min_solutions=1),
        True,
    ))
    results.append(check(
        "rich hand [1,2,3,6,8] has >= 4 solutions",
        has_min_solutions([1, 2, 3, 6, 8], min_solutions=4),
        True,
    ))
    # An unsolvable hand cannot have any solutions
    results.append(check(
        "unsolvable [1,1,1,1,1] has 0 solutions",
        has_min_solutions([1, 1, 1, 1, 1], min_solutions=1),
        False,
    ))
    # min_solutions=1 matches is_solvable
    results.append(check(
        "min_solutions=1 agrees with is_solvable (True)",
        has_min_solutions([2, 3, 4, 5, 6], min_solutions=1),
        is_solvable([2, 3, 4, 5, 6]),
    ))
    results.append(check(
        "min_solutions=1 agrees with is_solvable (False)",
        has_min_solutions([1, 1, 1, 1, 1], min_solutions=1),
        is_solvable([1, 1, 1, 1, 1]),
    ))
    # A very high threshold a typical hand can't meet
    results.append(check(
        "unreachably high threshold (1000) → False",
        has_min_solutions([1, 2, 3, 6, 8], min_solutions=1000),
        False,
    ))
    return results


def test_symbolic_diversity_correct_only():
    print("\n=== calculate_symbolic_diversity_correct_only ===")
    results = []

    # Plan verification case:
    # group_rollouts = ["(1+2)*3", "(1+2)*3", "1+2+3"], correctness = [1, 1, 0]
    # Both correct responses share the same canonical form → d_0 = d_1 = 0
    group  = ["(1+2)*3", "(1+2)*3", "1+2+3"]
    flags  = [1.0, 1.0, 0.0]
    scores = calculate_symbolic_diversity_correct_only(group, flags)
    results.append(check(
        "both correct same form → d_0 = 0",
        scores[0],
        0.0,
    ))
    results.append(check(
        "both correct same form → d_1 = 0",
        scores[1],
        0.0,
    ))
    results.append(check(
        "incorrect response → d_2 = 0",
        scores[2],
        0.0,
    ))

    # Two correct with different forms → d_i = 1.0
    group2  = ["(1+2)*3", "1*2+3+4", "garbage"]
    flags2  = [1.0, 1.0, 0.0]
    scores2 = calculate_symbolic_diversity_correct_only(group2, flags2)
    results.append(check(
        "two correct different forms → d_0 = 1.0",
        scores2[0],
        1.0,
    ))
    results.append(check(
        "two correct different forms → d_1 = 1.0",
        scores2[1],
        1.0,
    ))

    # Only one correct response → score must be 0 (no peers to compare)
    group3  = ["(1+2)*3", "wrong", "wrong"]
    flags3  = [1.0, 0.0, 0.0]
    scores3 = calculate_symbolic_diversity_correct_only(group3, flags3)
    results.append(check(
        "single correct response → d_0 = 0",
        scores3[0],
        0.0,
    ))

    # All incorrect → all zeros
    group4  = ["wrong", "wrong", "wrong"]
    flags4  = [0.0, 0.0, 0.0]
    scores4 = calculate_symbolic_diversity_correct_only(group4, flags4)
    results.append(check(
        "all incorrect → all 0.0",
        all(s == 0.0 for s in scores4),
        True,
    ))

    # Mixed: 3 correct (2 same form, 1 different) + 1 incorrect
    # d for same-form pair = 1/2 (one other correct same, one different)
    group5 = ["(1+2)*3", "(1+2)*3", "1*2*3", "bad"]
    flags5 = [1.0, 1.0, 1.0, 0.0]
    scores5 = calculate_symbolic_diversity_correct_only(group5, flags5)
    results.append(check(
        "2 same + 1 different: same-form score = 0.5",
        round(scores5[0], 3),
        0.5,
    ))
    results.append(check(
        "2 same + 1 different: unique-form score = 1.0",
        scores5[2],
        1.0,
    ))
    results.append(check(
        "incorrect in mixed group → 0.0",
        scores5[3],
        0.0,
    ))

    return results


def test_reward_combination():
    print("\n=== combined reward (correctness + diversity) ===")
    # Simulate what compute_combined_rewards does, without importing train script
    numbers = [1, 2, 3, 6, 8]
    responses = [
        "(8*6)+3-2-1",   # correct, canonical form A
        "(8*6)-1+3-2",   # correct, same canonical form as above after sort? Let's check
        "(8*6)+3-1-2",   # correct, same form A
        "8*6+3",         # wrong (only 3 numbers used)
    ]
    lambda_div = 0.1

    correct = [float(verify_game48(r, numbers)) for r in responses]
    diversity = calculate_symbolic_diversity(responses)
    combined = [c + lambda_div * c * d for c, d in zip(correct, diversity)]

    print(f"  correctness: {correct}")
    print(f"  diversity:   {[round(d,3) for d in diversity]}")
    print(f"  combined:    {[round(c,3) for c in combined]}")

    results = []
    results.append(check("incorrect response earns 0", combined[3], 0.0))
    results.append(check("correct response earns >= 1.0", combined[0] >= 1.0, True))
    return results


if __name__ == "__main__":
    all_results = []
    all_results += test_verifier()
    all_results += test_solvability()
    all_results += test_canonical_form()
    all_results += test_symbolic_diversity()
    all_results += test_symbolic_diversity_correct_only()
    all_results += test_min_solutions()
    all_results += test_reward_combination()

    passed = sum(all_results)
    total  = len(all_results)
    print(f"\n{'='*40}")
    print(f"  {passed}/{total} tests passed")
    print(f"{'='*40}")
    sys.exit(0 if passed == total else 1)
