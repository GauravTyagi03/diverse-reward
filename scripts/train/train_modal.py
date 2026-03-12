"""
GRPO fine-tuning on Modal using TRL (≥ 0.12) + LoRA.
Mirrors train_game48.py but runs on a Modal GPU instead of Tinker.

One-time setup:
    pip install modal
    modal setup
    modal secret create wandb-secret WANDB_API_KEY=<your-key>

Launch (uses defaults: instruct model, λ=1.0, diver run):
    modal run scripts/train/train_modal.py

Launch with custom args:
    modal run scripts/train/train_modal.py -- \\
        --lambda-diversity 0.0 --run-name baseline

List / download checkpoints saved to the grpo-checkpoints Volume:
    modal volume ls grpo-checkpoints
    modal volume get grpo-checkpoints <remote-path> <local-dest>

Serve a trained checkpoint for eval (see serve_modal.py):
    set MODEL_NAME="/checkpoints/<run-name>/merged" in serve_modal.py
"""

import modal

# --------------------------------------------------------------------------
# Modal infrastructure
# --------------------------------------------------------------------------
APP_NAME = "grpo-game48"
app = modal.App(APP_NAME)

checkpoint_vol = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)
model_vol      = modal.Volume.from_name("vllm-model-cache", create_if_missing=True)

# copy_local_dir is evaluated when you run `modal run` (from the repo root),
# so paths are relative to wherever you invoke modal from.
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=5.3.0",
        "trl>=0.15.0,<0.16.0",
        "peft>=0.12.0",
        "accelerate>=0.34.0",
        "datasets>=2.20.0",
        "pandas>=2.0",
        "pyarrow>=16.0",
        "wandb",
        "huggingface_hub[hf_transfer]>=0.23",
        "tqdm",
        "google-generativeai>=0.8.0",   # Gemini fallback extractor
        "mergekit",
        "llm_blender"
        # Optional fast linear-attention kernels (causal-conv1d + FLA) are
        # intentionally not installed in the base image because Modal's mirror
        # currently resolves causal-conv1d to source distributions that require
        # nvcc during build. Training runs with Transformers' fallback kernels.
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "PYTHONPATH": "/app",
        "TOKENIZERS_PARALLELISM": "false",  # prevents fork-based hangs on old kernels
    })
    .add_local_dir("deepscaler", remote_path="/app/deepscaler")
    .add_local_dir("verl",       remote_path="/app/verl")
    .add_local_dir("dataset",    remote_path="/app/dataset")
)


# --------------------------------------------------------------------------
# Training function (runs on Modal GPU)
# --------------------------------------------------------------------------
@app.function(
    image=train_image,
    gpu="A100-80GB",               # Larger VRAM headroom for GRPO rollouts
    timeout=3600 * 10,        # 10-hour max per run
    scaledown_window=300,
    volumes={
        "/model-cache":  model_vol,
        "/checkpoints":  checkpoint_vol,
    },
    secrets=[
        modal.Secret.from_name("wandb-secret"),
        modal.Secret.from_name("google-api-secret"),  # GOOGLE_API_KEY for Gemini fallback
    ],
)
def train(
    model_name:                  str   = "Qwen/Qwen3.5-4B",
    train_parquet:               str   = "/app/dataset/game48/5k_dataset/train.parquet",
    lambda_diversity:            float = 1.0,
    group_size:                  int   = 4,      # G: rollouts per prompt
    batch_size:                  int   = 4,      # prompts per device per step
    gradient_accumulation_steps: int   = 4,      # effective prompts/step = 4*4 = 16
    learning_rate:               float = 1e-6,
    lora_rank:                   int   = 32,
    max_new_tokens:              int   = 1024,
    num_epochs:                  int   = 3,      # multiple passes over 5k → ~1k steps
    save_steps:                  int   = 100,
    run_name:                    str   = "diver",
    use_chat:                    bool  = True,   # False for base models
):
    import os
    import re

    import torch
    import pandas as pd
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---------------------------------------------------------------------------
    # Compatibility shims — must run BEFORE importing trl.
    #
    # TRL 0.15.x pulls in two packages at import time that we don't use and
    # that conflict with our environment:
    #
    #   vllm        — hard-imported in grpo_trainer.py / vllm_client.py even
    #                 when use_vllm=False.  Installing it causes pip resolution
    #                 failures due to its massive dependency tree.
    #
    #   llm_blender — imported in judges.py; its blender_utils.py does
    #                 `from transformers.utils.hub import TRANSFORMERS_CACHE`
    #                 which was removed in transformers 5.x.
    #
    # Fix: intercept every vllm.* import with a stub meta-path finder, and
    # patch TRANSFORMERS_CACHE back into transformers.utils.hub so llm_blender
    # can be imported without error.
    # ---------------------------------------------------------------------------
    import sys
    import types
    import importlib.abc
    import importlib.util

    class _StubModule(types.ModuleType):
        """A module stub whose non-dunder attributes are themselves stubs."""
        def __getattr__(self, name: str):
            # Let Python handle dunder lookups normally so __file__, __spec__,
            # etc. raise AttributeError rather than returning a stub that breaks
            # os.stat() and other path-expecting callers.
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            child = _StubModule(f"{self.__name__}.{name}")
            object.__setattr__(self, name, child)
            return child
        def __call__(self, *args, **kwargs):
            return None

    class _VllmStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        """Intercepts any vllm.* import and returns a stub module."""
        def find_spec(self, fullname, path, target=None):
            if fullname == "vllm" or fullname.startswith("vllm."):
                return importlib.util.spec_from_loader(
                    fullname, self, origin="stub", is_package=True
                )
        def create_module(self, spec):
            return _StubModule(spec.name)
        def exec_module(self, module):
            pass  # nothing to execute

    sys.meta_path.insert(0, _VllmStubFinder())

    # transformers 5.x removed TRANSFORMERS_CACHE; restore it for llm_blender.
    import transformers.utils.hub as _hub
    if not hasattr(_hub, "TRANSFORMERS_CACHE"):
        _hub.TRANSFORMERS_CACHE = os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        )
    del _hub

    from trl import GRPOConfig, GRPOTrainer

    from deepscaler.rewards.game48_reward import extract_game48_answer, verify_game48, TARGET
    from verl.div_src.diversity_metric import calculate_symbolic_diversity_correct_only

    os.environ.setdefault("HF_HOME", "/model-cache/hub")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/model-cache/hub")

    # ------------------------------------------------------------------
    # Expression extraction helpers (same as train_game48.py)
    # ------------------------------------------------------------------
    _EXPR_CHAR_RE = re.compile(r"[0-9+\-*/().\s]+")

    def _normalize_operators(text: str) -> str:
        return (
            text.replace("×", "*").replace("÷", "/")
                .replace("−", "-").replace("–", "-").replace("—", "-")
        )

    # Extracts content from <valid_solution>...</valid_solution> tags.
    # The model may emit multiple; we take the last one.
    _VALID_SOLUTION_RE = re.compile(
        r"<valid_solution>(.*?)</valid_solution>",
        re.IGNORECASE | re.DOTALL,
    )

    # ------------------------------------------------------------------
    # Gemini fallback extractor — called only when all regex passes fail.
    # Lazy-initialised on first use to avoid import overhead on happy path.
    # ------------------------------------------------------------------
    _gemini_model = None

    def _gemini_extract(response: str, numbers: list[int]) -> str | None:
        """
        Ask Gemini Flash Lite to find the last valid arithmetic expression the
        model concluded was correct (e.g. said 'this works', '= 48', etc.).
        Returns the raw expression string, or None if nothing was found.

        The result is always verified with verify_game48 before being trusted,
        so Gemini hallucinating a wrong expression is harmless — it just scores 0.
        """
        nonlocal _gemini_model
        try:
            if _gemini_model is None:
                import google.generativeai as genai
                genai.configure(api_key=os.environ["GOOGLE_API_SECRET"])
                _gemini_model = genai.GenerativeModel("gemini-3-flash-preview")

            prompt = (
                f"A math solver was trying to reach {TARGET} using these numbers exactly once: {numbers}\n"
                f"Operations allowed: +, -, *, / and parentheses.\n\n"
                f"Read the solver's output. Find the LAST arithmetic expression it concluded was correct "
                f"The response should be a fairly short, valid arithmatic expression with no text"
                f"(look for phrases like 'this works', '= {TARGET}', 'valid', 'check:', etc.).\n"
                f"The expression might be stated in prose and need to be inferred from context.\n\n"
                f"Example:\n"
                f"Solver output:\n"
                f"Let's try to get 48 via $6 * 8$.\n"
                f"Remaining: 1, 2, 4.\n"
                f"Need to make 1 or 0 using 1, 2, 4 and append to $6*8$.\n"
                f"If $6*8 + (2+4-1-5)$?\n"
                f"If $(6/1) * 8 + (2-4)$? $48 - 2 = 46$.\n"
                f"If $(6*8) * (4/2 - 1)$?\n"
                f"$(4/2) = 2$. $2-1 = 1$.\n"
                f"So $6 * 8 * (1 + 2 - 4)$? $48 * (-1)$ No.\n"
                f"$6 * 8 * (4/2 - 1)$? $6 * 8 * 1 = 48$.\n"
                f"Check numbers: 6, 8, 4, 2, 1.\n"
                f"Expression: $6 * 8 * (4/2 - 1)$.\n"
                f"All numbers 1, 2, 4, 6, 8 used?\n"
                f"Yes. 6, 8, 4, 2, 1.\n"
                f"Order:\n"
                f"1 / 2 / 4? No, 4/2 is 2.\n"
                f"Then 2 - 1 = 1.\n"
                f"Then 6 * 8 * 1 = 48.\n"
                f"So $(4 / 2 - 1)$ uses 4, 2, 1.\n"
                f"Remaining 6, 8.\n"
                f"$6 * 8 * (4 / 2 - 1)$\n"
                f"Check numbers: 6, 8, 4, 2, 1. All present.\n"
                f"Value: $48 * (2 - 1) = 48$.\n"
                f"This seems valid.\n"
                f"Return: 6 * 8 * (4/2 - 1)\n\n"
                f"Return ONLY the raw arithmetic expression (e.g. '(8 - 2) * (4 + 3) + 6').\n"
                f"If no valid solution was found or expressed, return exactly: NONE\n\n"
                f"Solver output:\n{response}"
            )
            result = _gemini_model.generate_content(prompt)
            extracted = result.text.strip()
            if not extracted or extracted.upper() == "NONE":
                print(f"[Gemini fallback] no solution found for nums={numbers}")
                return None
            expr = _normalize_operators(extracted).strip("` \n\t")
            print(f"[Gemini fallback] extracted {expr!r} for nums={numbers}")
            return expr
        except Exception as exc:
            import traceback
            print(f"[Gemini fallback] ERROR for nums={numbers}: {exc}")
            print(traceback.format_exc())
            return None

    _extract_call = 0

    def _extract_expression_only(response: str, numbers: list[int] | None = None) -> str:
        nonlocal _extract_call
        debug = _extract_call < 8   # log first 8 calls to diagnose extraction path
        _extract_call += 1

        matches = _VALID_SOLUTION_RE.findall(response)
        if debug:
            print(f"[extract #{_extract_call}] valid_solution tags found: {len(matches)}")

        if matches:
            answer_section = matches[-1].strip("` \n\t")
            normalized = _normalize_operators(answer_section)
            arith_matches = [m.group(0).strip() for m in _EXPR_CHAR_RE.finditer(normalized)]
            arith_matches = [m for m in arith_matches if any(c.isdigit() for c in m) and any(op in m for op in "+-*/")]
            if debug:
                print(f"[extract #{_extract_call}] tag content: {answer_section!r} → arith_matches: {arith_matches}")
            if arith_matches:
                return " ".join(arith_matches[-1].split())

        if debug:
            print(f"[extract #{_extract_call}] falling back to Gemini. numbers type={type(numbers)}, is None={numbers is None}")

        if numbers is not None:
            gemini_result = _gemini_extract(response, numbers)
            if gemini_result:
                print(f"[Gemini fallback] extracted: {gemini_result!r}")
                return gemini_result

        if debug:
            print(f"[extract #{_extract_call}] all passes failed, returning raw response (len={len(response)})")
        return response.strip()

    def _completion_to_text(completion: object) -> str:
        """Convert TRL completion payloads (str/dict/chat-message-list) to text."""
        if isinstance(completion, str):
            return completion

        if isinstance(completion, dict):
            content = completion.get("content", "")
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

        if isinstance(completion, list):
            # Chat-style completion: list[{"role": "...", "content": ...}, ...]
            parts: list[str] = []
            for message in completion:
                parts.append(_completion_to_text(message))
            return "\n".join(p for p in parts if p)

        return str(completion)

    # ------------------------------------------------------------------
    # Dataset
    # TRL's GRPOTrainer expects a "prompt" column.  For instruct models,
    # format as a list of chat messages so TRL applies the chat template.
    # For base models, keep the raw string.
    # ------------------------------------------------------------------
    # Keep thinking short so the model always has tokens left to emit solutions.
    # Qwen3-Instruct respects explicit token budgets stated in the system prompt.
    _THINKING_BUDGET = 300   # tokens reserved for <think> block
    _SYSTEM_PROMPT = (
        f"You solve arithmetic puzzles by combining provided numbers using +, -, *, /, and () to reach a target.\n\n"
        f"RULES:\n"
        f"1. Keep your scratchpad reasoning extremely brief. Use pure math notation and drop ALL conversational filler (e.g., no 'Let's try', no 'Maybe').\n"
        f"2. Work systematically and abandon dead ends immediately.\n"
        f"3. You have a strict limit of _THINKING_BUDGET tokens.\n\n"
        f"EXAMPLE:\n"
        f"Target: 48. Nums: 2, 3, 4, 6, 8.\n"
        f"8 * 6 = 48. Need 6 from 2, 3, 4, 6 -> 6 used twice. Invalid.\n"
        f"12 * 4 = 48. Have 4. Need 12 from 2, 3, 6, 8 -> 6+8-2 = 12.\n"
        f"Check: (6+8-2) * 4. Unused 3. Invalid.\n"
        f"(8-2)*(4+3)+6 = 6*7+6 = 48. This works, let me put this in solution format and keep thinking.\n"
        f"<valid_solution>some_expression</valid_solution>\n\n"
        f"important instruction: When you find a valid expression, wrap it in valid solution formatting before moving on with further reasoning. :\n"
        f"<valid_solution>some_expression</valid_solution>"
        f"If you do not do this, the solution will not be captured and you will recieve no reward."
    )

    # Pre-apply the chat template ourselves so TRL receives plain strings.
    # Passing chat-message dicts to TRL causes it to call apply_chat_template
    # without the Qwen3-required enable_thinking kwarg, producing a malformed
    # prompt that the model cannot interpret.
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    df = pd.read_parquet(train_parquet)
    records = []
    for idx, (_, row) in enumerate(df.iterrows()):
        if use_chat:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": row["prompt"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        else:
            prompt = row["prompt"]
        if idx == 0:
            print(f"\n[PROMPT DEBUG] First formatted prompt:\n{repr(prompt)}\n")
        records.append({"prompt": prompt, "numbers": list(row["numbers"])})
    dataset = Dataset.from_list(records)

    # ------------------------------------------------------------------
    # Reward function
    #
    # TRL calls this with all P*G completions for the current rollout
    # batch.  Dataset columns are repeated G times so that:
    #   completions[i*G : (i+1)*G]  ← the G responses for prompt i
    #   numbers[i*G]                 ← same numbers repeated G times
    # ------------------------------------------------------------------
    _log_call = 0  # only log the first few reward_fn calls to avoid log spam

    def reward_fn(completions: list, numbers: list, **_) -> list[float]:
        nonlocal _log_call
        verbose = _log_call < 3
        _log_call += 1

        all_rewards: list[float] = []
        for group_idx, start in enumerate(range(0, len(completions), group_size)):
            group = completions[start : start + group_size]
            nums  = list(numbers[start])
            texts     = [_completion_to_text(r) for r in group]
            extracted = [_extract_expression_only(t, nums) for t in texts]
            correctness = [float(verify_game48(e, nums)) for e in extracted]
            diversity   = calculate_symbolic_diversity_correct_only(extracted, correctness)
            rewards     = [c + lambda_diversity * c * d for c, d in zip(correctness, diversity)]
            all_rewards.extend(rewards)

            if verbose and group_idx == 0:
                print(f"\n{'='*60}")
                print(f"[reward_fn call={_log_call}] nums={nums}")
                print(f"  completions type: {type(group[0])}")
                print(f"  raw completion[0] repr: {repr(group[0])[:200]}")
                for i, (text, ext, correct, reward) in enumerate(
                    zip(texts, extracted, correctness, rewards)
                ):
                    print(f"  [{i}] correct={correct} reward={reward:.2f} len={len(text)}")
                    print(f"       extracted : {ext!r}")
                    print(f"       full response:\n{text}")
                print(f"{'='*60}\n")

        return all_rewards

    # ------------------------------------------------------------------
    # LoRA config — target all projection matrices in Qwen3/LLaMA-style arch
    # ------------------------------------------------------------------
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ------------------------------------------------------------------
    # GRPO training config
    # ------------------------------------------------------------------
    # TRL requires per_device_train_batch_size to be divisible by num_generations
    # so that each training mini-batch contains only complete groups.
    if batch_size % group_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size}) — "
            "TRL needs complete groups in each mini-batch for advantage normalisation."
        )

    output_dir = f"/checkpoints/{run_name}"
    grpo_config = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        num_generations=group_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        max_completion_length=max_new_tokens,
        temperature=1.0,
        beta=0.0,             # pure GRPO (no KL penalty); set >0 for regularisation
        bf16=True,
        gradient_checkpointing=True,  # recompute activations to save ~30-40 GB VRAM
        dataloader_num_workers=0,     # old kernel (4.4) can't fork DataLoader workers
        logging_steps=1,
        save_steps=save_steps,
        save_total_limit=3,
        remove_unused_columns=False,   # keep "numbers" column for the reward fn
        report_to="wandb",
        run_name=f"{model_name.split('/')[-1]}_lam{lambda_diversity}_{run_name}",
    )

    # ------------------------------------------------------------------
    # Resume detection
    #
    # If output_dir already contains a checkpoint from a previous (possibly
    # interrupted) run, TRL will restore model weights, optimizer state, and
    # dataloader position so training continues exactly where it left off.
    # Re-running the shell script is therefore safe and idempotent.
    # ------------------------------------------------------------------
    from transformers.trainer_utils import get_last_checkpoint

    last_checkpoint = None
    if os.path.isdir(output_dir):
        last_checkpoint = get_last_checkpoint(output_dir)
        if last_checkpoint:
            print(f"Resuming from checkpoint: {last_checkpoint}")
        else:
            print(f"Starting fresh run in {output_dir}")
    else:
        print(f"Starting fresh run in {output_dir}")

    # ------------------------------------------------------------------
    # Volume commit callback
    #
    # Modal only durably persists Volume writes when commit() is called.
    # Without this, a job that hits the timeout leaves no checkpoints.
    # This callback commits after every TRL checkpoint save so that
    # re-running the script can always resume from the latest saved step.
    # ------------------------------------------------------------------
    from transformers import TrainerCallback

    class _CommitCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            print(f"  [Modal] committing checkpoint-{state.global_step} to Volume...")
            checkpoint_vol.commit()

    class _RestoreKVCacheCallback(TrainerCallback):
        """
        gradient_checkpointing_enable() permanently sets model.config.use_cache=False.
        Restore it to True so that generation (which runs in eval mode via the
        monkey-patch below) can actually use the KV cache and produce coherent output.
        """
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if model is not None:
                model.config.use_cache = True
                print("[_RestoreKVCacheCallback] use_cache restored to True")

    # ------------------------------------------------------------------
    # Load model + apply LoRA
    #
    # We pre-load and apply PEFT ourselves instead of passing the model
    # name string + peft_config to GRPOTrainer because of two TRL 0.16.x
    # bugs:
    #   1. TRL injects `use_cache` into from_pretrained kwargs →
    #      TypeError on newer model classes whose __init__ only takes config.
    #   2. After PEFT wrapping, TRL does model.warnings_issued[...] = True
    #      but PeftModel's __getattr__ proxy doesn't expose class-level dicts
    #      from the base model → AttributeError.
    # Both are avoided by owning the load + wrap ourselves.
    # ------------------------------------------------------------------
    print(f"Loading model {model_name} ...")
    loaded_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
    )

    # ------------------------------------------------------------------
    # Sanity-check: verify the loaded model generates coherent text
    # before any PEFT / TRL involvement.
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[SANITY] model config: {loaded_model.config.model_type}, "
          f"vocab={loaded_model.config.vocab_size}, "
          f"name_or_path={loaded_model.config.name_or_path}")
    _sanity_msgs = [{"role": "user", "content": "What is 6 + 7?"}]
    try:
        _sanity_prompt = tokenizer.apply_chat_template(
            _sanity_msgs, tokenize=False, add_generation_prompt=True
        )
    except TypeError:
        _sanity_prompt = "What is 6 + 7?"
    _sanity_ids = tokenizer(_sanity_prompt, return_tensors="pt").input_ids.to(loaded_model.device)
    with torch.no_grad():
        _sanity_out = loaded_model.generate(_sanity_ids, max_new_tokens=60, do_sample=False)
    _sanity_text = tokenizer.decode(_sanity_out[0][_sanity_ids.shape[1]:], skip_special_tokens=True)
    print(f"[SANITY] prompt : {repr(_sanity_prompt[-80:])}")
    print(f"[SANITY] response: {repr(_sanity_text)}")
    print(f"{'='*60}\n")

    peft_model = get_peft_model(loaded_model, lora_config)
    # Patch the attribute TRL 0.16.x expects on the wrapped model.
    peft_model.warnings_issued = {}

    # ------------------------------------------------------------------
    # Monkey-patch generate to always run in eval mode.
    #
    # Qwen3's DecoderLayer.forward() has an explicit check:
    #   if self.gradient_checkpointing and self.training:
    #       past_key_values = None
    # TRL calls model.generate() while model.training=True, so even if
    # use_cache=True in config, Qwen3 silently disables the KV cache,
    # causing O(t²) attention → silent OOM mid-sequence → garbage output.
    # Switching to eval mode for the duration of generate() makes the
    # check False, so past_key_values (KV cache) is used normally.
    # ------------------------------------------------------------------
    import functools

    _orig_generate = peft_model.generate

    @functools.wraps(_orig_generate)
    def _generate_in_eval_mode(*args, **kwargs):
        was_training = peft_model.training
        peft_model.eval()
        try:
            return _orig_generate(*args, **kwargs)
        finally:
            if was_training:
                peft_model.train()

    peft_model.generate = _generate_in_eval_mode

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    class _CompatGRPOTrainer(GRPOTrainer):
        """
        Compatibility shim for transformers versions where Trainer calls
        _get_train_sampler(train_dataset) instead of _get_train_sampler().
        """

        def _get_train_sampler(self, *args, **kwargs):
            return super()._get_train_sampler()

    trainer = _CompatGRPOTrainer(
        model=peft_model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=reward_fn,
        # peft_config omitted — LoRA already applied above
        callbacks=[_CommitCallback(), _RestoreKVCacheCallback()],
    )
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # Save both the LoRA adapter and a merged (base + LoRA) copy.
    # The merged copy can be loaded directly by serve_modal.py for eval.
    trainer.save_model(output_dir)

    print("Merging LoRA weights into base model...")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{output_dir}/merged")
    trainer.tokenizer.save_pretrained(f"{output_dir}/merged")

    checkpoint_vol.commit()
    print(f"Checkpoint saved to grpo-checkpoints:{output_dir}/merged")
    print("To serve: set MODEL_NAME = f'/checkpoints/{run_name}/merged' in serve_modal.py")


# --------------------------------------------------------------------------
# Local entrypoint — parses CLI args and calls train.remote()
# --------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    model_name:        str   = "Qwen/Qwen3-4B-Instruct-2507",
    lambda_diversity:  float = 1.0,
    group_size:        int   = 4,
    batch_size:        int   = 4,
    grad_accum:        int   = 4,
    learning_rate:     float = 1e-6,
    lora_rank:         int   = 32,
    max_tokens:        int   = 1024,
    epochs:            int   = 3,
    save_every:        int   = 100,
    run_name:          str   = "diver",
    use_chat:          bool  = True,
    train_parquet:     str   = "/app/dataset/game48/5k_dataset/train.parquet",
):
    if batch_size % group_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size}) — "
            "TRL needs complete groups in each mini-batch for advantage normalisation."
        )

    print(
        f"Launching GRPO on Modal | model={model_name} | "
        f"λ={lambda_diversity} | G={group_size} | run={run_name}"
    )
    train.remote(
        model_name=model_name,
        train_parquet=train_parquet,
        lambda_diversity=lambda_diversity,
        group_size=group_size,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        max_new_tokens=max_tokens,
        num_epochs=epochs,
        save_steps=save_every,
        run_name=run_name,
        use_chat=use_chat,
    )
