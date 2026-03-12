"""
Offline dataset generator for the Game of 48 (5-card variant).

Generates problems where five integers (drawn from 1-13, like a standard deck)
can be combined with +, -, *, / and parentheses to equal exactly 48.  Only
problems that have at least one valid solution are kept — this guarantees
non-zero training signal from the start.

Output: three parquet files (train / val / test) with schema:
    prompt        str         chat-style user message
    numbers       list[int]   the five card values
    trace_id      str         unique id for deduplication / logging

Usage:
    python scripts/data/prepare_game48.py \
        --n_train 10000 --n_val 500 --n_test 500 \
        --seed 42 --out_dir dataset/game48/
"""

import argparse
import itertools
import json
import pathlib
import random
import uuid

import pandas as pd

from deepscaler.rewards.game48_reward import has_min_solutions, N_CARDS, TARGET


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

def build_prompt(numbers: list[int]) -> str:
    nums_str = " ".join(str(n) for n in numbers)
    return (
        f"Using the numbers {nums_str}, write an arithmetic expression using "
        f"+, -, *, / and parentheses that equals exactly {TARGET}. "
        f"You must use each number exactly once. "
        f"Whenever you find a valid expression, wrap it as:\n"
        f"<valid_solution>some_expression</valid_solution>"
    )


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_solvable_hands(
    n: int,
    candidates: list[int],
    rng: random.Random,
    min_solutions: int = 4,
    max_attempts: int = 100_000,
) -> list[list[int]]:
    """
    Sample 5-number hands (with replacement from candidates) until we have
    `n` distinct hands that each have at least `min_solutions` structurally
    distinct valid expressions.  Hands are stored as sorted tuples to
    deduplicate across the full dataset.
    """
    seen: set[tuple] = set()
    results: list[list[int]] = []
    attempts = 0

    log_every = max(1, n // 10)
    while len(results) < n and attempts < max_attempts:
        attempts += 1
        hand = sorted(rng.choices(candidates, k=N_CARDS))
        key = tuple(hand)
        if key in seen:
            continue
        seen.add(key)
        if has_min_solutions(hand, min_solutions):
            results.append(hand)
            if len(results) % log_every == 0:
                reject_rate = 1.0 - len(results) / max(1, len(seen))
                print(f"  {len(results)}/{n} hands found  "
                      f"(attempts={attempts}, reject_rate={reject_rate:.1%})")

    if len(results) < n:
        print(
            f"Warning: only found {len(results)} qualifying hands "
            f"after {attempts} attempts (requested {n}, min_solutions={min_solutions})."
        )
    return results


def hands_to_dataframe(hands: list[list[int]]) -> pd.DataFrame:
    rows = []
    for hand in hands:
        rows.append(
            {
                "trace_id": str(uuid.uuid4()),
                "numbers": hand,
                "prompt": build_prompt(hand),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate Game of 48 dataset")
    parser.add_argument("--n_train", type=int, default=10_000)
    parser.add_argument("--n_val",   type=int, default=500)
    parser.add_argument("--n_test",  type=int, default=500)
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="dataset/game48/")
    parser.add_argument(
        "--candidates", type=int, nargs="+", default=list(range(1, 14)),
        help="Card values to sample from (default: 1-13)"
    )
    parser.add_argument(
        "--min_solutions", type=int, default=4,
        help="Minimum number of structurally distinct valid expressions a hand "
             "must have to be included in the dataset (default: 4). "
             "Hands with fewer distinct solution structures are discarded, "
             "ensuring every training problem has a rich enough solution space "
             "for the diversity reward to be meaningful."
    )
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    total_needed = args.n_train + args.n_val + args.n_test

    print(f"Generating {total_needed} hands "
          f"(target={TARGET}, n_cards={N_CARDS}, "
          f"candidates={args.candidates[0]}–{args.candidates[-1]}, "
          f"min_solutions={args.min_solutions})…")

    all_hands = generate_solvable_hands(total_needed, args.candidates, rng, args.min_solutions)

    train_hands = all_hands[:args.n_train]
    val_hands   = all_hands[args.n_train : args.n_train + args.n_val]
    test_hands  = all_hands[args.n_train + args.n_val :]

    splits = {"train": train_hands, "val": val_hands, "test": test_hands}
    for split_name, hands in splits.items():
        df = hands_to_dataframe(hands)
        out_path = out_dir / f"{split_name}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  Saved {len(df):>6} rows → {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
