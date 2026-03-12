"""
Standalone evaluator for any OpenAI-compatible endpoint (vLLM, Ollama, Modal, …).

Generates k responses per test prompt and computes the same four metrics as
eval_game48.py (Pass@1, Pass@k, Unique Correct@k, Avg Symbolic Diversity).

Usage — base model via Modal+vLLM:
    python scripts/eval/eval_openai.py \
        base_url="https://<modal-endpoint>/v1" \
        model_name="Qwen/Qwen3-4B" \
        test_parquet="dataset/game48/1k_dataset/test.parquet" \
        use_chat=False

Usage — instruct model:
    python scripts/eval/eval_openai.py \
        base_url="https://<modal-endpoint>/v1" \
        model_name="Qwen/Qwen3-4B-Instruct-2507" \
        use_chat=True
"""

import asyncio
import logging
import re
from pathlib import Path

import chz
import pandas as pd
from openai import AsyncOpenAI
from tqdm import tqdm

from deepscaler.rewards.game48_reward import extract_game48_answer, verify_game48
from verl.div_src.diversity_metric import canonical_form

logger = logging.getLogger(__name__)

_EXPR_CHAR_RE = re.compile(r"[0-9+\-*/().\s]+")


def _normalize_operators(text: str) -> str:
    return (
        text.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )


def _extract_expression_only(response: str) -> str:
    """Extract an arithmetic expression from a possibly long model response."""
    candidate = _normalize_operators(extract_game48_answer(response)).strip("` \n\t")

    if candidate and _EXPR_CHAR_RE.fullmatch(candidate):
        return " ".join(candidate.split())

    normalized = _normalize_operators(response)
    matches = [m.group(0).strip() for m in _EXPR_CHAR_RE.finditer(normalized)]
    matches = [m for m in matches if any(ch.isdigit() for ch in m) and any(op in m for op in "+-*/")]
    if matches:
        return " ".join(matches[-1].split())

    return candidate or response.strip()


def avg_symbolic_diversity(correct_expressions: list[str]) -> float:
    """Pairwise structural diversity among a set of correct solutions.

    Returns the fraction of (i, j) pairs where canonical(s_i) != canonical(s_j).
    Returns 0.0 if fewer than 2 correct solutions.
    """
    n = len(correct_expressions)
    if n < 2:
        return 0.0
    forms = [canonical_form(e) for e in correct_expressions]
    n_pairs = n * (n - 1)
    n_different = sum(
        1
        for i in range(n)
        for j in range(n)
        if i != j and forms[i] != forms[j]
    )
    return n_different / n_pairs


@chz.chz
class Config:
    base_url: str = "http://localhost:8000/v1"
    model_name: str = "Qwen/Qwen3-4B"
    test_parquet: str = "dataset/game48/1k_dataset/test.parquet"
    k: int = 8
    max_tokens: int = 1024
    temperature: float = 1.0
    batch_size: int = 32      # max concurrent API requests
    use_chat: bool = False    # True for instruct models (chat completions), False for base


async def _sample_one(
    client: AsyncOpenAI,
    prompt: str,
    config: Config,
    semaphore: asyncio.Semaphore,
) -> list[str]:
    """Sample k responses for a single prompt."""
    async with semaphore:
        if config.use_chat:
            response = await client.chat.completions.create(
                model=config.model_name,
                messages=[{"role": "user", "content": prompt}],
                n=config.k,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )
            return [choice.message.content or "" for choice in response.choices]
        else:
            response = await client.completions.create(
                model=config.model_name,
                prompt=prompt,
                n=config.k,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )
            return [choice.text for choice in response.choices]


async def _evaluate(config: Config) -> dict[str, float]:
    df = pd.read_parquet(config.test_parquet)
    rows = list(df.iterrows())
    logger.info(f"Evaluating {len(rows)} test prompts with k={config.k} via {config.base_url}")

    client = AsyncOpenAI(base_url=config.base_url, api_key="EMPTY")
    semaphore = asyncio.Semaphore(config.batch_size)

    tasks = [_sample_one(client, row["prompt"], config, semaphore) for _, row in rows]

    pass1_scores:          list[float] = []
    passk_scores:          list[float] = []
    unique_correct_scores: list[int]   = []
    sym_div_scores:        list[float] = []
    n_printed = 0

    logger.info("Sampling responses...")
    all_responses: list[list[str]] = await asyncio.gather(*tasks)

    for (_, row), responses in zip(rows, all_responses):
        numbers   = list(row["numbers"])
        extracted = [_extract_expression_only(r) for r in responses]

        if n_printed < 10:
            n_printed += 1
            print(f"\n--- Trial {n_printed} | numbers={numbers} ---")
            for expr in extracted:
                tag     = "✓" if verify_game48(expr, numbers) else "✗"
                preview = expr.replace("\n", "\\n")
                if len(preview) > 180:
                    preview = preview[:177] + "..."
                print(f"  [{tag}] {preview!r}")

        correct_responses = [e for e in extracted if verify_game48(e, numbers)]
        unique_correct    = list(
            {canonical_form(e): e for e in correct_responses if canonical_form(e) is not None}.values()
        )

        pass1            = float(len(extracted) > 0 and verify_game48(extracted[0], numbers))
        passk            = float(len(correct_responses) > 0)
        unique_correct_k = len(unique_correct)
        sym_div          = avg_symbolic_diversity(unique_correct)

        pass1_scores.append(pass1)
        passk_scores.append(passk)
        unique_correct_scores.append(unique_correct_k)
        sym_div_scores.append(sym_div)

    n = len(pass1_scores)
    results = {
        "eval/pass_at_1":           sum(pass1_scores) / n,
        "eval/pass_at_k":           sum(passk_scores) / n,
        "eval/unique_correct_at_k": sum(unique_correct_scores) / n,
        "eval/avg_symbolic_div":    sum(sym_div_scores) / n,
        "eval/k":                   float(config.k),
        "eval/n_test":              float(n),
    }

    print("\n" + "=" * 50)
    for key, val in results.items():
        print(f"  {key:<30} {val:.4f}")
    print("=" * 50)

    return results


def main(config: Config):
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_evaluate(config))


if __name__ == "__main__":
    chz.nested_entrypoint(main)
