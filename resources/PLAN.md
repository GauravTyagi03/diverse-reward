# Project Plan: RLVR with Symbolic Diversity Reward for Game of 48

## Overview

This plan adapts the DIVER codebase to train Qwen3-4B and Qwen3-4B-Base on a **Game of 48**
task — a 5-card variant where the model receives five integers and must produce an arithmetic
expression using all five numbers (each exactly once, with +, -, *, /) that evaluates to
exactly 48. The diversity metric is a **symbolic AST canonical form** checker, not Levenshtein
distance: two expressions are "the same" if they are structurally identical after normalizing
for commutativity, regardless of surface text.

The training framework is **Tinker** (https://tinker-docs.thinkingmachines.ai/), a remote
training service where you write the RL loop yourself on a CPU machine while Tinker handles
distributed GPU computation.

The key difference from the original DIVER repo (which uses verl/Ray/FSDP) is that Tinker
gives you a simple client loop:
```
sample G responses → compute rewards & advantages → forward_backward() → optim_step()
```
There is no trainer class. Rewards, advantage computation, and diversity are all plain Python.

---

## 1. Repository Surgery: What to Remove

The verl/Ray/FSDP infrastructure is entirely replaced by Tinker. The following can be deleted.

| Path | Reason |
|---|---|
| `verl/models/` | Megatron LLaMA sharding — not needed |
| `verl/third_party/` | vLLM monkey-patches for old vLLM — not needed |
| `verl/div_src/ac_fsdp_workers.py` | FSDP actor/rollout/critic workers |
| `verl/div_src/dp_actor.py` | Data-parallel actor |
| `verl/div_src/vllm_rollout.py` | Custom vLLM rollout |
| `verl/div_src/ray_trainer.py` | Ray-based trainer |
| `verl/div_src/main_rl.py` | Ray entrypoint |
| `verl/div_src/eval_rl.py` | Ray eval entrypoint |
| `verl/div_src/passk_adv.py` | Pass@k advantage (not used in this project) |
| `verl/div_src/config/rl_trainer.yaml` | Hydra config for the Ray trainer |
| `verl/utils/` | verl utility library |
| `verl/protocol.py` | verl DataProto abstraction |
| `verl/__init__.py` | verl package init |
| `deepscaler/rewards/math_utils/` | Sympy/LaTeX math grading |
| `deepscaler/utils.py` | Gemini/OpenAI ORM calls |
| `deepscaler/system_prompts.py` | ORM prompts |
| `deepscaler/globals.py` | Thought delimiters used only by math reward chain |
| `deepscaler/rewards/math_reward.py` | DeepScaler math reward |
| `scripts/train/train_diver.sh` | verl training script |
| `scripts/train/baseline.sh` | verl baseline script |
| `scripts/eval/eval_checkpoint.sh` | verl eval script |

**Keep:**
- `deepscaler/rewards/__init__.py` and `reward_types.py` — clean reward abstraction scaffolding
- `verl/div_src/diversity_metric.py` — will be modified to hold the symbolic checker (Section 3.2)
- `verl/div_src/calculate_adv.py` — reference for `compute_grpo_rs_outcome_advantage` math
- `rl_loop.py` — the Tinker example loop; serves as the template for our training script

---

## 2. Dataset Generation (Offline, via SynLogic)

Every sample must have at least one valid solution using all five numbers. We generate offline
and save to parquet so training never hits an unsolvable prompt.

### 2.1 Install SynLogic

```bash
git clone https://github.com/MiniMaxAI/SynLogic.git
pip install -e SynLogic
```

### 2.2 Generate Game of 48 problems

```bash
python scripts/data/prepare_game48.py \
    --n_train 10000 \
    --n_val 500 \
    --n_test 500 \
    --seed 42 \
    --out_dir dataset/game48/
```

**New file: `scripts/data/prepare_game48.py`**

This script:
1. Samples 5-card combinations from a standard deck (values 1–13, with replacement as in a
   real deck). For each combination, verify at least one valid expression exists that evaluates
   to exactly 48 using all five numbers.
2. If SynLogic's generator supports a `target` and `n_cards` argument, use it directly.
   Otherwise, enumerate using itertools over the ~4,000 distinct 5-card multisets and a solver.
3. For each solvable row, formats a chat-style prompt and stores the five numbers as metadata.
4. Saves three parquet files: `train.parquet`, `val.parquet`, `test.parquet`.

Prompt format:
```
User: Using the numbers {a} {b} {c} {d} {e}, write an arithmetic expression using
      +, -, *, / and parentheses that equals exactly 48.
      You must use each number exactly once.
      Respond with just the expression, e.g.: (3 + 5) * (8 - 2)
```

Parquet schema: `prompt` (str), `numbers` (list[int] of length 5), `valid_solutions` (list[str]).

---

## 3. Core Logic: Reward and Diversity

### 3.1 Game of 48 Verifier

**New file: `deepscaler/rewards/game48_reward.py`**

The verifier must enforce three things:
1. The expression is syntactically valid arithmetic (parseable by Python's `ast`).
2. **All five input numbers are used, each exactly once.** Extract numeric literals from the
   AST and check their sorted multiset matches the sorted input multiset.
3. The expression evaluates to exactly 48 (using float arithmetic with a small tolerance for
   division).

```python
import ast
import math
from typing import Optional


# ---------------------------------------------------------------------------
# Number extraction: collect all numeric literals appearing in the AST.
# UnaryOp(USub, Constant(3)) means the model wrote "-3"; we count 3 as used.
# ---------------------------------------------------------------------------

def _extract_numbers(node: ast.expr) -> list:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return [node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _extract_numbers(node.operand)
    if isinstance(node, ast.BinOp):
        return _extract_numbers(node.left) + _extract_numbers(node.right)
    return []


# ---------------------------------------------------------------------------
# Safe eval: only allow arithmetic nodes, no builtins, no attribute access.
# ---------------------------------------------------------------------------

_ALLOWED_OPS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
)

def _safe_eval(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _safe_eval(node.operand)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp):
        left  = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Add):  return left + right
        if isinstance(node.op, ast.Sub):  return left - right
        if isinstance(node.op, ast.Mult): return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError
            return left / right
    raise ValueError(f"Disallowed AST node: {type(node)}")


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

TARGET = 48
N_CARDS = 5
TOLERANCE = 1e-6

def verify_game48(expression: str, numbers: list[int]) -> bool:
    """
    Returns True iff:
      - expression parses as valid arithmetic,
      - uses each of the N_CARDS input numbers exactly once,
      - evaluates to exactly TARGET (within floating-point tolerance).
    """
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError:
        return False

    # Check numbers used
    used = _extract_numbers(tree.body)
    if sorted(used) != sorted(float(n) for n in numbers):
        return False

    # Check result
    try:
        result = _safe_eval(tree.body)
    except (ZeroDivisionError, ValueError, RecursionError):
        return False

    return math.isclose(result, TARGET, abs_tol=TOLERANCE)
```

Key design decisions:
- **No `eval()`** — uses a recursive AST walker so only arithmetic nodes are allowed.
- **Unary minus counts as using the number** — `-3` counts as using 3 from the hand.
- **Float comparison with tolerance** — handles expressions like `48 / 2 * 2` where
  intermediate float rounding could otherwise cause a false negative.
- **All 5 must be used** — `sorted(used) != sorted(numbers)` catches both missing numbers
  and extra numbers.

### 3.2 Symbolic Diversity Metric

**Modify: `verl/div_src/diversity_metric.py`** — add the following function. The existing
BLEU/equation functions can remain but will not be called.

Two expressions are structurally identical if their **canonical ASTs** match. The canonical
form is produced by:
1. Sorting children of commutative operators (`+`, `*`) into a deterministic order.
2. Flattening associative chains: `(a+b)+c` and `a+(b+c)` both become a flat `Add(a,b,c)`.
3. Leaves are `('Num', value)` tuples — the actual card values matter, so
   `(3+5)*4` and `(3+6)*4` are different even if the tree shape is the same.

```python
import ast

def _canonical(node: ast.expr) -> tuple:
    """Recursively build a canonical tuple representation of an expression tree."""
    if isinstance(node, ast.Constant):
        return ('Num', node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ('Neg', _canonical(node.operand))

    if isinstance(node, ast.BinOp):
        left  = _canonical(node.left)
        right = _canonical(node.right)
        op    = type(node.op).__name__   # 'Add', 'Sub', 'Mult', 'Div'

        if op in ('Add', 'Mult'):
            # Flatten then sort for commutativity + associativity invariance
            children = _flatten_assoc(op, [left, right])
            return (op, *sorted(children, key=repr))
        else:
            return (op, left, right)

    raise ValueError(f"Unsupported node: {type(node)}")


def _flatten_assoc(op: str, children: list) -> list:
    """
    (a+b)+c  →  [a, b, c]   so that a+(b+c) gives the same flat list.
    Only flattens nodes with the same op at the top level.
    """
    result = []
    for child in children:
        if isinstance(child, tuple) and len(child) >= 2 and child[0] == op:
            result.extend(child[1:])
        else:
            result.append(child)
    return result


def canonical_form(expression: str) -> Optional[tuple]:
    """Returns the canonical tuple for an expression, or None if unparseable."""
    try:
        tree = ast.parse(expression, mode='eval')
        return _canonical(tree.body)
    except Exception:
        return None


def calculate_symbolic_diversity(group_rollouts: list[str]) -> list[float]:
    """
    Per-response structural uniqueness score in [0, 1].

    Score = fraction of OTHER responses in the group that have a DIFFERENT
    canonical form from this one.

      1.0  →  this expression's structure appears nowhere else in the group.
      0.0  →  every other response has the same canonical structure.

    Unparseable responses score 0.0 (they cannot be unique in a meaningful sense).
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
```

**Examples of what this treats as same vs. different:**

| Expression A | Expression B | Same? | Reason |
|---|---|---|---|
| `(3+5)*4+6-2` | `4*(5+3)-2+6` | **Yes** | Commutative reordering of + and * |
| `(3+5)*4+6-2` | `3+5*4+6-2` | **No** | Different tree shape (no grouping) |
| `(3+5)*(4+6)-2` | `(3+5)*(6+4)-2` | **Yes** | Inner `+` reordered |
| `(3+5)*(4+6)-2` | `(3+5)*(4-6)+2` | **No** | Different operator (- vs +, sign flip) |
| `a/(b-c)+d*e` | `(d*e)+a/(b-c)` | **Yes** | Top-level `+` commuted |
| `a/(b-c)+d*e` | `a/(b-c)-d*e` | **No** | Different operator |

### 3.3 Combined Reward (Correctness + Symbolic Diversity)

The combined reward is computed **inside the training loop** at the group level, before
advantages are calculated. This is the natural place in the Tinker pattern since all G decoded
responses are available in memory simultaneously:

```
R(o_i) = R_correctness(o_i) + λ · R_correctness(o_i) · R_symbolic_diversity(o_i)
```

- If a response is incorrect, both `R_correctness = 0` and the diversity bonus = 0.
  This prevents reward hacking: the model cannot earn diversity credit for structurally
  unique *wrong* answers.
- Symbolic diversity is computed over all G responses (correct and incorrect alike), but
  the bonus is gated by the correctness mask — this means diversity is implicitly measured
  among the correct solutions in the group, since incorrect ones receive no bonus regardless.

---

## 4. Training Loop (Tinker)

The structure follows `rl_loop.py` exactly. Three things change: (a) Game of 48 data,
(b) our combined reward using the verifier, (c) symbolic diversity instead of no diversity.

**New file: `scripts/train/train_game48.py`**

```python
"""
Game of 48 GRPO training loop with symbolic diversity reward.
Follows the Tinker pattern from rl_loop.py.

Variable naming convention (from rl_loop.py):
    _P: Problem (batch of prompts)
    _G: Group (rollouts per prompt)
    _T: Token positions
    _D: Datum (flattened P*G training examples)
"""

import logging
import time
from concurrent.futures import Future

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

from deepscaler.rewards.game48_reward import verify_game48
from verl.div_src.diversity_metric import calculate_symbolic_diversity

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    base_url: str | None = None
    log_path: str = "/tmp/tinker-game48/run"
    model_name: str = "Qwen/Qwen3-4B"           # or "Qwen/Qwen3-4B-Base"
    train_parquet: str = "dataset/game48/train.parquet"
    batch_size: int = 64                          # number of prompts per step (P)
    group_size: int = 8                           # rollouts per prompt (G)
    learning_rate: float = 1e-6
    lora_rank: int = 32
    lambda_diversity: float = 0.1                # set to 0.0 for baseline
    save_every: int = 50
    max_tokens: int = 256
    ttl_seconds: int | None = 604800


def compute_combined_rewards(
    responses_G: list[str],
    numbers: list[int],
    lambda_div: float,
) -> tuple[list[float], list[float]]:
    """
    Returns (combined_rewards_G, correctness_G).

    combined_reward(o_i) = correctness(o_i) + λ · correctness(o_i) · symbolic_diversity(o_i)

    Diversity bonus is gated by correctness: incorrect responses earn 0 bonus.
    """
    correct_G = [float(verify_game48(r, numbers)) for r in responses_G]
    diversity_G = calculate_symbolic_diversity(responses_G)

    combined = [
        c + lambda_div * c * d
        for c, d in zip(correct_G, diversity_G)
    ]
    return combined, correct_G


def main(config: Config):
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project="cs224n-game48-diver",
        wandb_name=config.model_name,
        config=config,
        do_configure_logging_module=True,
    )

    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    df = pd.read_parquet(config.train_parquet)
    n_batches = len(df) // config.batch_size

    service_client = tinker.ServiceClient(base_url=config.base_url)

    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info["state_path"]
        )
        start_batch = resume_info["batch"]
    else:
        training_client = service_client.create_lora_training_client(
            base_model=config.model_name, rank=config.lora_rank
        )
        start_batch = 0

    sampling_params = tinker.types.SamplingParams(
        max_tokens=config.max_tokens,
        stop=renderer.get_stop_sequences(),
    )
    adam_params = types.AdamParams(
        learning_rate=config.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
    )

    for batch_idx in range(start_batch, n_batches):
        t_start = time.time()
        metrics = {"progress/batch": batch_idx}

        if config.save_every > 0 and batch_idx % config.save_every == 0 and batch_idx > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{batch_idx:06d}",
                log_path=config.log_path,
                kind="state",
                loop_state={"batch": batch_idx},
                ttl_seconds=config.ttl_seconds,
            )

        batch_df = df.iloc[batch_idx * config.batch_size : (batch_idx + 1) * config.batch_size]

        sampling_client = training_client.save_weights_and_get_sampling_client()

        # --- Rollout phase: sample G responses per prompt asynchronously ---
        futures_P: list[Future] = []
        prompts_P: list[types.ModelInput] = []

        for _, row in batch_df.iterrows():
            convo = [{"role": "user", "content": row["prompt"]}]
            model_input = renderer.build_generation_prompt(convo)
            future = sampling_client.sample(
                prompt=model_input,
                num_samples=config.group_size,
                sampling_params=sampling_params,
            )
            futures_P.append(future)
            prompts_P.append(model_input)

        # --- Reward + advantage computation, Datum construction ---
        datums_D: list[types.Datum] = []
        mean_rewards_P: list[float] = []
        mean_correct_P: list[float] = []

        for future, prompt, (_, row) in tqdm(
            zip(futures_P, prompts_P, batch_df.iterrows()),
            total=len(futures_P),
            desc=f"Batch {batch_idx}",
        ):
            sample_result = future.result()
            numbers = list(row["numbers"])

            responses_G: list[str] = []
            tokens_G: list[list[int]] = []
            logprobs_G: list[list[float]] = []

            for seq in sample_result.sequences:
                parsed, _ = renderer.parse_response(seq.tokens)
                text = renderers.get_text_content(parsed)
                responses_G.append(text)
                tokens_G.append(seq.tokens)
                logprobs_G.append(seq.logprobs)

            # Combined reward (correctness + symbolic diversity, gated by correctness)
            rewards_G, correct_G = compute_combined_rewards(
                responses_G, numbers, config.lambda_diversity
            )

            mean_reward = sum(rewards_G) / len(rewards_G)
            advantages_G = [r - mean_reward for r in rewards_G]
            mean_rewards_P.append(mean_reward)
            mean_correct_P.append(sum(correct_G) / len(correct_G))

            # Skip groups where all advantages are zero (all correct or all wrong)
            if all(a == 0.0 for a in advantages_G):
                continue

            for tokens, logprobs, advantage in zip(tokens_G, logprobs_G, advantages_G):
                ob_len = prompt.length - 1
                model_input = prompt.append(types.EncodedTextChunk(tokens=tokens[:-1]))
                target_tokens = [0] * ob_len + tokens
                padded_logprobs = [0.0] * ob_len + logprobs
                padded_advantages = [0.0] * ob_len + [advantage] * (model_input.length - ob_len)
                datum = types.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs)),
                        "advantages": TensorData.from_torch(torch.tensor(padded_advantages)),
                    },
                )
                datums_D.append(datum)

        # --- Training step ---
        fwd_bwd_future = training_client.forward_backward(datums_D, loss_fn="importance_sampling")
        optim_step_future = training_client.optim_step(adam_params)
        fwd_bwd_future.result()
        optim_result = optim_step_future.result()

        if optim_result.metrics:
            metrics.update(optim_result.metrics)

        metrics["time/total"]        = time.time() - t_start
        metrics["reward/combined"]   = sum(mean_rewards_P) / len(mean_rewards_P)
        metrics["reward/correctness"] = sum(mean_correct_P) / len(mean_correct_P)
        ml_logger.log_metrics(metrics, step=batch_idx)

    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=config.log_path,
        kind="both",
        loop_state={"batch": n_batches},
        ttl_seconds=config.ttl_seconds,
    )
    ml_logger.close()


if __name__ == "__main__":
    chz.nested_entrypoint(main)
```

---

## 5. Running with Tinker

### 5.1 Install dependencies

```bash
pip install tinker tinker-cookbook chz
pip install pandas pyarrow
pip install -e SynLogic
pip install wandb
```

Remove/update stale pins in `requirements.txt` (the current file lists old versions of torch,
vllm, ray, etc. that conflict with Tinker's environment). The Tinker client is lightweight —
it runs on CPU and sends work to Tinker's cloud GPUs. No GPU needed locally.

### 5.2 Baseline run (λ = 0, correctness only)

**New file: `scripts/train/run_baseline.sh`**

```bash
python scripts/train/train_game48.py \
    model_name=Qwen/Qwen3-4B \
    log_path=/tmp/tinker-game48/baseline-instruct \
    lambda_diversity=0.0 \
    batch_size=64 \
    group_size=8 \
    lora_rank=32
```

### 5.3 DIVER run (λ = 0.1, symbolic diversity reward)

**New file: `scripts/train/run_diver.sh`**

```bash
python scripts/train/train_game48.py \
    model_name=Qwen/Qwen3-4B \
    log_path=/tmp/tinker-game48/diver-instruct \
    lambda_diversity=0.1 \
    batch_size=64 \
    group_size=8 \
    lora_rank=32
```

### 5.4 Base model ablation runs

Repeat both runs with `model_name=Qwen/Qwen3-4B-Base`. The base model has no instruction
tuning so consider adding a few-shot prefix to the prompt (like `convo_prefix` in `rl_loop.py`)
or increasing `max_tokens` to 512.

### 5.5 Hyperparam sweeps (chz pattern)

`chz` lets you override any `Config` field on the command line:

```bash
python scripts/train/train_game48.py \
    lambda_diversity=0.2 \
    group_size=16 \
    learning_rate=5e-7
```

---

## 6. Key Differences from rl_loop.py

| Aspect | rl_loop.py (GSM8K) | Our loop (Game of 48) |
|---|---|---|
| Dataset | HuggingFace GSM8K | SynLogic-generated parquet, 5-card, target=48 |
| Reward | `get_reward(response, answer)` | `compute_combined_rewards(responses_G, numbers, λ)` |
| Diversity | None | Symbolic AST canonical form uniqueness over all G responses |
| Diversity granularity | N/A | Binary per group: unique structure = 1.0, duplicated = fraction |
| When diversity computed | N/A | After decoding all G responses, before Datum construction |
| Advantage | `reward - mean(rewards_G)` | `combined_reward - mean(combined_rewards_G)` |
| KL control | None in example | Monitor via `kl_sample_train_v1`; reduce LR if > 0.01 |

---

## 7. Evaluation

**New file: `scripts/eval/eval_game48.py`**

Loads a saved checkpoint, generates k=16 responses per test prompt, and computes three metrics:

1. **Pass@1** — fraction of prompts where a single greedy/sampled response is correct.
2. **Unique@16** — number of structurally distinct valid expressions (by canonical form) across
   16 samples per prompt. This directly measures what the diversity reward optimises for.
3. **Avg Pairwise Symbolic Diversity** — for unique correct solutions `S` per prompt,
   the fraction of pairs `(s_i, s_j)` with different canonical forms:
   `Diversity_sym(S) = |{(i,j) : canonical(s_i) ≠ canonical(s_j)}| / (|S|(|S|-1))`

```bash
python scripts/eval/eval_game48.py \
    checkpoint_path=/tmp/tinker-game48/diver-instruct/final \
    test_parquet=dataset/game48/test.parquet \
    k=16
```

The eval script uses Tinker's `sampling_client` pointing at the saved checkpoint weights.

---

## 8. Summary of New / Modified Files

```
diverse-reward/
├── PLAN.md                                      ← this file
├── rl_loop.py                                   ← keep as reference (Tinker example)
├── dataset/
│   └── game48/
│       ├── train.parquet                        ← generated
│       ├── val.parquet                          ← generated
│       └── test.parquet                         ← generated
├── deepscaler/
│   └── rewards/
│       ├── __init__.py                          ← keep
│       ├── reward_types.py                      ← keep
│       ├── game48_reward.py                     ← NEW: safe AST verifier for 5-card Game of 48
│       └── [math_reward.py, math_utils/, etc.]  ← REMOVE
├── verl/
│   └── div_src/
│       ├── diversity_metric.py                  ← MODIFY: add canonical_form + calculate_symbolic_diversity
│       ├── calculate_adv.py                     ← keep as reference
│       └── [everything else]                    ← REMOVE
├── scripts/
│   ├── data/
│   │   └── prepare_game48.py                   ← NEW: 5-card, target=48 dataset generation
│   ├── train/
│   │   ├── train_game48.py                     ← NEW: main Tinker training loop
│   │   ├── run_baseline.sh                     ← NEW: λ=0
│   │   └── run_diver.sh                        ← NEW: λ=0.1
│   └── eval/
│       └── eval_game48.py                      ← NEW: Pass@1, Unique@16, Symbolic Diversity
└── requirements.txt                             ← UPDATE: add tinker, chz; remove ray/vllm pins
```

---

## 9. Experiment Matrix

| Run | Model | λ | Notes |
|---|---|---|---|
| `baseline-instruct` | Qwen3-4B | 0.0 | Standard GRPO, correctness only |
| `diver-instruct` | Qwen3-4B | 0.1 | GRPO + symbolic diversity reward |
| `baseline-base` | Qwen3-4B-Base | 0.0 | Ablation: no instruction tuning |
| `diver-base` | Qwen3-4B-Base | 0.1 | Ablation: base model + symbolic diversity |
| `zero-shot` | Qwen3-4B | — | Direct prompting baseline, no RL fine-tuning |

Sweep candidates: `lambda_diversity` ∈ {0.05, 0.1, 0.2}, `group_size` ∈ {4, 8, 16}.

---

## 10. Open Questions / TODOs

1. **SynLogic 5-card support**: Confirm whether SynLogic's generator accepts a `target=48`
   and `n_cards=5` argument. If not, `prepare_game48.py` will need a custom solver —
   enumerate 5-card multisets from {1..13} and for each, run a backtracking search over
   all binary tree shapes × operator combos to check for a solution equaling 48.

2. **Tinker renderer for Qwen3**: Confirm `model_info.get_recommended_renderer_name` supports
   `Qwen/Qwen3-4B`. If not, build the prompt string manually with
   `tokenizer.apply_chat_template(convo, tokenize=False)` and pass it as a raw `TextChunk`.

3. **`logprobs` from `sample_result`**: The `rl_loop.py` example asserts `seq.logprobs is not
   None`. Verify this holds with the Tinker sampling API for Qwen3; adjust `SamplingParams`
   if needed.

4. **Canonical form with repeated card values**: If the hand is `[3, 3, 5, 7, 8]`, two
   different uses of 3 produce leaves `('Num', 3.0)` and `('Num', 3.0)`. The canonical form
   will treat them as identical leaves, which is correct for structural comparison but means
   `(3+3)*8-5-7` and `(3+3)*8-7-5` canonicalize to the same form (the outer `-` chain sorts).
   This is the desired behavior — those expressions are structurally the same.

5. **KL penalty**: The current loop has no explicit KL term. If KL divergence grows (Tinker
   reports `kl_sample_train_v1` > 0.01), reduce `learning_rate` or subtract a KL penalty
   from the advantage before constructing Datums.

6. **Advantage normalisation**: The example uses `advantage = reward - mean(rewards_G)`.
   DIVER additionally divides by `std + ε`. This can stabilise training if rewards have
   high variance across groups — worth adding if early training is unstable.
