"""
Game of 48 GRPO training loop with symbolic diversity reward.
Follows the Tinker pattern from rl_loop.py.

Variable naming convention (from rl_loop.py):
    _P: Problem dimension (different prompts in a batch)
    _G: Group dimension (multiple rollouts per prompt for GRPO)
    _T: Token/Time dimension (sequence positions)
    _D: Datum dimension (training examples after flattening P*G)
"""

import logging
import os
import re
import time
from concurrent.futures import Future
from pathlib import Path

import chz
import pandas as pd
import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tqdm import tqdm

from deepscaler.rewards.game48_reward import extract_game48_answer, verify_game48
from verl.div_src.diversity_metric import calculate_symbolic_diversity_correct_only

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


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
_VALID_SOLUTION_RE = re.compile(r"<valid_solution>(.*?)</valid_solution>", re.IGNORECASE | re.DOTALL)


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
      1) Last <valid_solution>...</valid_solution> tag (emitted inline during thinking).
      2) Last "Answer:" line in the post-</think> section.
      3) Raw response as fallback.
    """
    # Pass 1: last <valid_solution> tag anywhere in the response.
    tag_matches = _VALID_SOLUTION_RE.findall(response)
    if tag_matches:
        candidate = _normalize_operators(tag_matches[-1]).strip("` \n\t")
        if candidate:
            return " ".join(candidate.split())

    # Pass 2: "Answer:" line, searched in post-</think> section first.
    if "</think>" in response:
        answer_section = response[response.rindex("</think>") + len("</think>"):].strip()
    else:
        answer_section = response

    candidate = _normalize_operators(extract_game48_answer(answer_section)).strip("` \n\t")
    if candidate and _EXPR_CHAR_RE.fullmatch(candidate):
        return " ".join(candidate.split())

    # Pass 3: last arithmetic-looking segment anywhere in the response (noisy fallback).
    normalized = _normalize_operators(response)
    arith_matches = [m.group(0).strip() for m in _EXPR_CHAR_RE.finditer(normalized)]
    arith_matches = [m for m in arith_matches if any(ch.isdigit() for ch in m) and any(op in m for op in "+-*/")]
    if arith_matches:
        return " ".join(arith_matches[-1].split())

    return candidate or response.strip()


@chz.chz
class Config:
    base_url: str | None = None
    # log_path is where checkpoints.jsonl is written — must be a persistent directory.
    # The actual model weights live on Tinker's servers; checkpoints.jsonl is the
    # local index mapping checkpoint names to tinker:// paths for resuming / eval.
    log_path: str = "runs/game48/diver"
    model_name: str = "Qwen/Qwen3-8B"  # swap to base model for ablation
    train_parquet: str = "dataset/game48/5k_dataset/train.parquet"
    batch_size: int = 64                           # number of prompts per step (P)
    group_size: int = 8                            # rollouts per prompt (G)
    learning_rate: float = 1e-6
    lora_rank: int = 32
    lambda_diversity: float = 1.0                 # set to 0.0 for baseline run
    epochs: int = 1                               # passes over the training dataset
    save_every: int = 50                           # 0 = disabled
    temperature: float = 1.0                      # rollout sampling temperature; keep at 1.0 for diversity
    max_tokens: int = 1024


def compute_combined_rewards(
    responses_G: list[str],
    numbers: list[int],
    lambda_div: float,
) -> tuple[list[float], list[float]]:
    """
    Compute per-response rewards for one GRPO group.

    combined_reward(o_i) = correctness(o_i) + λ · correctness(o_i) · diversity(o_i)

    The diversity bonus is gated by correctness: an incorrect response earns
    zero bonus regardless of how structurally unique it is.  This prevents the
    model from gaming the diversity reward by producing creative wrong answers.

    Returns:
        combined_G:    list of G combined reward floats
        correctness_G: list of G binary correctness floats (for logging)
    """
    extracted_G   = [_extract_expression_only(r) for r in responses_G]
    correctness_G = [float(verify_game48(e, numbers)) for e in extracted_G]
    diversity_G   = calculate_symbolic_diversity_correct_only(extracted_G, correctness_G)

    combined_G = [
        c + lambda_div * c * d
        for c, d in zip(correctness_G, diversity_G)
    ]
    return combined_G, correctness_G


def main(config: Config):
    _load_dotenv_if_present()
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project="cs224n-game48-diver",
        wandb_name=f"{config.model_name.split('/')[-1]}_lam{config.lambda_diversity}",
        config=config,
        do_configure_logging_module=True,
    )

    tokenizer    = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer     = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Using renderer: {renderer_name}")

    df       = pd.read_parquet(config.train_parquet)
    if config.epochs > 1:
        df = pd.concat([df] * config.epochs, ignore_index=True)
    n_batches = len(df) // config.batch_size
    logger.info(
        f"Training for {n_batches} batches "
        f"({len(df) // config.epochs} problems × {config.epochs} epochs, "
        f"batch_size={config.batch_size})"
    )

    service_client = tinker.ServiceClient(base_url=config.base_url)

    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info["state_path"]
        )
        start_batch = resume_info["batch"]
        logger.info(f"Resuming from batch {start_batch}")
    else:
        training_client = service_client.create_lora_training_client(
            base_model=config.model_name, rank=config.lora_rank
        )
        start_batch = 0

    sampling_params = tinker.types.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=renderer.get_stop_sequences(),
    )
    adam_params = types.AdamParams(
        learning_rate=config.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
    )

    for batch_idx in range(start_batch, n_batches):
        t_start = time.time()
        metrics: dict[str, float] = {
            "progress/batch":     batch_idx,
            "progress/done_frac": (batch_idx + 1) / n_batches,
        }

        if config.save_every > 0 and batch_idx % config.save_every == 0 and batch_idx > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{batch_idx:06d}",
                log_path=config.log_path,
                kind="state",
                loop_state={"batch": batch_idx},
            )

        batch_df = df.iloc[batch_idx * config.batch_size : (batch_idx + 1) * config.batch_size]

        sampling_client = training_client.save_weights_and_get_sampling_client()

        # ------------------------------------------------------------------
        # Rollout phase: dispatch all P sampling requests asynchronously so
        # they run in parallel on the Tinker backend.
        # ------------------------------------------------------------------
        futures_P: list[Future]           = []
        prompts_P: list[types.ModelInput] = []

        for _, row in batch_df.iterrows():
            convo       = [{"role": "user", "content": row["prompt"]}]
            model_input = renderer.build_generation_prompt(convo)
            future      = sampling_client.sample(
                prompt=model_input,
                num_samples=config.group_size,
                sampling_params=sampling_params,
            )
            futures_P.append(future)
            prompts_P.append(model_input)

        # ------------------------------------------------------------------
        # Reward + advantage computation, then Datum construction.
        # All G responses for a prompt are available at once here, which is
        # why group-level diversity can be computed without framework support.
        # ------------------------------------------------------------------
        datums_D:       list[types.Datum] = []
        mean_rewards_P: list[float]       = []
        mean_correct_P: list[float]       = []

        for future, prompt, (_, row) in tqdm(
            zip(futures_P, prompts_P, batch_df.iterrows()),
            total=len(futures_P),
            desc=f"Batch {batch_idx}",
        ):
            sample_result = future.result()
            numbers       = list(row["numbers"])

            responses_G:  list[str]        = []
            tokens_G:     list[list[int]]  = []
            logprobs_G:   list[list[float]] = []

            for seq in sample_result.sequences:
                parsed, _   = renderer.parse_response(seq.tokens)
                text        = _message_to_text(parsed)
                responses_G.append(text)
                tokens_G.append(seq.tokens)
                assert seq.logprobs is not None, (
                    "logprobs missing — training sampling client should return them automatically; "
                    "ensure sampling_client comes from training_client.save_weights_and_get_sampling_client()"
                )
                logprobs_G.append(seq.logprobs)

            # Combined reward: correctness + diversity bonus (gated by correctness)
            rewards_G, correctness_G = compute_combined_rewards(
                responses_G, numbers, config.lambda_diversity
            )

            mean_reward = sum(rewards_G) / len(rewards_G)
            advantages_G = [r - mean_reward for r in rewards_G]

            mean_rewards_P.append(mean_reward)
            mean_correct_P.append(sum(correctness_G) / len(correctness_G))

            # Skip groups where every advantage is zero — this happens when all
            # G responses are correct (or all wrong) with identical diversity scores,
            # giving no training signal for this prompt.
            if all(a == 0.0 for a in advantages_G):
                continue

            for tokens, logprobs, advantage in zip(tokens_G, logprobs_G, advantages_G):
                ob_len     = prompt.length - 1
                model_input = prompt.append(types.EncodedTextChunk(tokens=tokens[:-1]))
                target_tokens    = [0]   * ob_len + tokens
                padded_logprobs  = [0.0] * ob_len + logprobs
                padded_advantages = (
                    [0.0] * ob_len + [advantage] * (model_input.length - ob_len)
                )
                assert (
                    model_input.length
                    == len(target_tokens)
                    == len(padded_logprobs)
                    == len(padded_advantages)
                )
                datum = types.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs":      TensorData.from_torch(torch.tensor(padded_logprobs)),
                        "advantages":    TensorData.from_torch(torch.tensor(padded_advantages)),
                    },
                )
                datums_D.append(datum)

        # ------------------------------------------------------------------
        # Training step: forward+backward then optimiser update.
        # Both calls return futures; we block on them sequentially so that
        # optim_step always runs after gradients are ready.
        # ------------------------------------------------------------------
        fwd_bwd_future   = training_client.forward_backward(datums_D, loss_fn="importance_sampling")
        optim_step_future = training_client.optim_step(adam_params)
        fwd_bwd_future.result()
        optim_result = optim_step_future.result()

        if optim_result.metrics:
            metrics.update(optim_result.metrics)

        metrics["time/total"]         = time.time() - t_start
        metrics["reward/combined"]    = sum(mean_rewards_P) / len(mean_rewards_P)
        metrics["reward/correctness"] = sum(mean_correct_P) / len(mean_correct_P)
        # diversity = (combined - correctness) / (λ * correctness), averaged only over
        # correct responses to avoid division-by-zero from all-wrong batches
        correct_mask = [c > 0 for c in mean_correct_P]
        if config.lambda_diversity != 0 and any(correct_mask):
            mean_div = sum(
                (r - c) / (config.lambda_diversity * c)
                for r, c in zip(mean_rewards_P, mean_correct_P)
                if c > 0
            ) / sum(correct_mask)
            metrics["reward/diversity"] = mean_div
        ml_logger.log_metrics(metrics, step=batch_idx)

    # Final checkpoint: kind="both" saves the LoRA state (for resuming) AND
    # a sampler-ready copy (for eval via create_sampling_client(model_path=...)).
    # Both paths are appended to log_path/checkpoints.jsonl.
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=config.log_path,
        kind="both",
        loop_state={"batch": n_batches},
    )
    ml_logger.close()
    logger.info("Training complete.")


if __name__ == "__main__":
    chz.nested_entrypoint(main)
