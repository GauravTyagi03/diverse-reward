"""
Evaluation script for Game of 48 checkpoints.

Generates k responses per test prompt and computes four metrics:

  Pass@1
    Fraction of prompts where the first sampled response is correct.
    (Uses the same verifier as training — exact match to 48, all 5 numbers used.)

  Pass@k
    Fraction of prompts where at least one of k sampled responses is correct.

  Unique Correct@k
    For each prompt, the number of structurally distinct valid expressions
    found across k samples (counted by canonical AST form, not surface text).
    This directly measures what the diversity reward optimises for.

  Avg Symbolic Diversity
    For each prompt, the fraction of (correct solution, correct solution) pairs
    that have different canonical forms.  Averaged across the test set.
    A score of 1.0 means every pair of correct solutions has a different structure.

Usage:
    python scripts/eval/eval_game48.py \
        checkpoint_path=/tmp/tinker-game48/diver-instruct/final \
        test_parquet=dataset/game48/test.parquet \
        k=16
"""

import logging
import os
import re
from pathlib import Path

import chz
import pandas as pd
import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tqdm import tqdm

from deepscaler.rewards.game48_reward import extract_game48_answer, verify_game48
from verl.div_src.diversity_metric import canonical_form

logger = logging.getLogger(__name__)


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from repo-root .env into process env."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _message_to_text(message: object) -> str:
    """Extract assistant text from renderer.parse_response output."""
    if not isinstance(message, dict):
        return str(message)

    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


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
    """
    Extract an arithmetic expression from a possibly long model response.

    Priority:
      1) Existing `extract_game48_answer` helper (handles explicit "Answer: ...").
      2) Fallback to the last expression-like segment in the response.
    """
    candidate = _normalize_operators(extract_game48_answer(response)).strip("` \n\t")

    if candidate and _EXPR_CHAR_RE.fullmatch(candidate):
        return " ".join(candidate.split())

    normalized = _normalize_operators(response)
    matches = [m.group(0).strip() for m in _EXPR_CHAR_RE.finditer(normalized)]
    matches = [m for m in matches if any(ch.isdigit() for ch in m) and any(op in m for op in "+-*/")]
    if matches:
        return " ".join(matches[-1].split())

    # Final fallback: keep previous behavior.
    return candidate or response.strip()


@chz.chz
class EvalConfig:
    base_url: str | None = None
    # For baseline (no fine-tuning): leave checkpoint_path empty, set model_name.
    # For a trained checkpoint: set checkpoint_path to "tinker://run-id/weights/checkpoint-001".
    checkpoint_path: str = ""
    test_parquet: str = "dataset/game48/5k_dataset/test.parquet"
    log_path: str = "/tmp/tinker-game48/eval"
    model_name: str = "Qwen/Qwen3-8B-Base"
    wandb_project: str | None = None   # set to e.g. "cs224n-game48" to log to W&B
    k: int = 16                  # samples per prompt
    max_tokens: int = 1024
    temperature: float = 1.0
    batch_size: int = 32         # prompts to dispatch in parallel


def avg_symbolic_diversity(correct_expressions: list[str]) -> float:
    """
    Pairwise structural diversity among a set of correct solutions.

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


def main(config: EvalConfig):
    _load_dotenv_if_present()
    logging.basicConfig(level=logging.INFO)
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=None,
        config=config,
        do_configure_logging_module=True,
    )

    tokenizer     = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer      = renderers.get_renderer(renderer_name, tokenizer)

    df = pd.read_parquet(config.test_parquet)
    logger.info(f"Evaluating {len(df)} test prompts with k={config.k}")

    service_client = tinker.ServiceClient(base_url=config.base_url)
    if config.checkpoint_path:
        logger.info(f"Loading checkpoint: {config.checkpoint_path}")
        sampling_client = service_client.create_sampling_client(
            model_path=config.checkpoint_path
        )
    else:
        logger.info(f"Using base model: {config.model_name}")
        sampling_client = service_client.create_sampling_client(
            base_model=config.model_name
        )

    sampling_params = tinker.types.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=renderer.get_stop_sequences(),
    )

    pass1_scores:         list[float] = []
    passk_scores:         list[float] = []
    unique_correct_scores: list[int]  = []
    sym_div_scores:       list[float] = []
    n_printed = 0

    # Process in batches to keep memory bounded
    for batch_start in range(0, len(df), config.batch_size):
        batch_df = df.iloc[batch_start : batch_start + config.batch_size]

        # Dispatch all sampling requests asynchronously
        futures = []
        for _, row in batch_df.iterrows():
            convo       = [{"role": "user", "content": row["prompt"]}]
            model_input = renderer.build_generation_prompt(convo)
            future      = sampling_client.sample(
                prompt=model_input,
                num_samples=config.k,
                sampling_params=sampling_params,
            )
            futures.append((future, list(row["numbers"])))

        for future, numbers in tqdm(futures, desc=f"Eval batch {batch_start}"):
            sample_result = future.result()

            responses = []
            for seq in sample_result.sequences:
                parsed, _ = renderer.parse_response(seq.tokens)
                responses.append(_message_to_text(parsed))

            extracted = [_extract_expression_only(r) for r in responses]

            if n_printed < 10:
                n_printed += 1
                print(f"\n--- Trial {n_printed} | numbers={numbers} ---")
                for expr in extracted:
                    tag = "✓" if verify_game48(expr, numbers) else "✗"
                    preview = expr.replace("\n", "\\n")
                    if len(preview) > 180:
                        preview = preview[:177] + "..."
                    print(f"  [{tag}] {preview!r}")

            correct_responses = [e for e in extracted if verify_game48(e, numbers)]
            unique_correct    = list({canonical_form(e): e for e in correct_responses if canonical_form(e) is not None}.values())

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
        "eval/pass_at_1":               sum(pass1_scores) / n,
        "eval/pass_at_k":               sum(passk_scores) / n,
        "eval/unique_correct_at_k":     sum(unique_correct_scores) / n,
        "eval/avg_symbolic_div":        sum(sym_div_scores) / n,
        "eval/k":                       config.k,
        "eval/n_test":                  n,
    }

    logger.info("=" * 50)
    for key, val in results.items():
        logger.info(f"  {key:<30} {val:.4f}")
    logger.info("=" * 50)

    ml_logger.log_metrics(results, step=0)
    ml_logger.close()


if __name__ == "__main__":
    chz.nested_entrypoint(main)
