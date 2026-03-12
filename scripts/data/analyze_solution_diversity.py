"""
Analyze the dataset to see how many distinct canonical solution structures
exist per problem.  Problems with >= min_structures distinct solutions are
the richest training signal for the diversity reward.

Usage:
    python scripts/data/analyze_solution_diversity.py \
        parquet=dataset/game48/5k_dataset/train.parquet \
        min_structures=3
"""

import sys
sys.path.insert(0, ".")

import itertools
from collections import Counter

import chz
import pandas as pd

from deepscaler.rewards.game48_reward import verify_game48
from verl.div_src.diversity_metric import canonical_form


@chz.chz
class Config:
    parquet: str = "dataset/game48/5k_dataset/train.parquet"
    min_structures: int = 3   # threshold for "rich" problems
    output_parquet: str = ""  # if set, write filtered dataset here


def _all_expressions(numbers: list[int]) -> list[str]:
    """
    Enumerate all arithmetic expressions using each number exactly once
    with the four basic operations (+, -, *, /).
    Returns valid (evaluates-to-48) expression strings.
    """
    ops = ["+", "-", "*", "/"]

    def _build(nums):
        if len(nums) == 1:
            yield str(nums[0])
            return
        for i in range(len(nums)):
            left_num = nums[i]
            rest = nums[:i] + nums[i+1:]
            for right_expr in _build(rest):
                for op in ops:
                    yield f"({left_num}{op}{right_expr})"
                    yield f"({right_expr}{op}{left_num})"

    valid = []
    for expr in _build(numbers):
        if verify_game48(expr, numbers):
            valid.append(expr)
    return valid


def count_distinct_structures(numbers: list[int]) -> int:
    """Count how many structurally distinct (canonical-form-unique) solutions exist."""
    valid = _all_expressions(numbers)
    forms = {canonical_form(e) for e in valid if canonical_form(e) is not None}
    return len(forms)


def main(config: Config):
    df = pd.read_parquet(config.parquet)
    print(f"Analyzing {len(df)} problems...")

    n_structures = []
    for _, row in df.iterrows():
        n = count_distinct_structures(list(row["numbers"]))
        n_structures.append(n)

    df["n_distinct_structures"] = n_structures

    counts = Counter(n_structures)
    print("\nDistribution of distinct canonical solution structures per problem:")
    print(f"  {'# structures':>14}  {'# problems':>12}  {'cumulative %':>13}")
    total = len(df)
    cumulative = 0
    for k in sorted(counts):
        cumulative += counts[k]
        print(f"  {k:>14}  {counts[k]:>12}  {100*cumulative/total:>12.1f}%")

    rich = (df["n_distinct_structures"] >= config.min_structures).sum()
    print(f"\nProblems with >= {config.min_structures} distinct structures: {rich} / {total} ({100*rich/total:.1f}%)")
    print(f"Mean distinct structures: {sum(n_structures)/len(n_structures):.2f}")

    if config.output_parquet:
        filtered = df[df["n_distinct_structures"] >= config.min_structures].drop(
            columns=["n_distinct_structures"]
        )
        filtered.to_parquet(config.output_parquet, index=False)
        print(f"\nFiltered dataset ({len(filtered)} problems) saved to {config.output_parquet}")


if __name__ == "__main__":
    chz.nested_entrypoint(main)
