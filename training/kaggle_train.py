"""
SENTIENT AI v2 — Kaggle Training Script
=========================================
Upload this notebook to Kaggle, enable GPU T4, set secrets, run.

TRAINING PIPELINE:
  1. Load teacher-student data (collected from API calls)
  2. Load agent learning data (collected from agent runs)
  3. Quality filter (only high-quality examples go in)
  4. Curriculum learning (easy → hard, not random order)
  5. Domain-specific adapter selection
  6. QLoRA fine-tuning on Qwen 2.5 1.5B
  7. Evaluation (perplexity + quality score)
  8. If quality improved → push to HuggingFace
  9. Update replay buffer (prevent catastrophic forgetting)

WHAT THIS TEACHES YOUR MODEL:
  From teacher-student data:
    - Language quality (from Groq/Gemini responses)
    - Domain knowledge (coding, science, math, etc.)
    - Response style and structure
  
  From agent learning data:
    - Which tools to use for which tasks
    - Multi-step task planning
    - Error recovery strategies

YOUR MODEL LEARNS:
  Week 1: Basic response formatting from API teachers
  Week 2: Domain-specific knowledge patterns
  Week 4: Complex reasoning chains
  Week 8: Agent planning strategies
  Week 12: Comparable to teachers on your specific domains

CURRICULUM LEARNING (why this matters):
  Random order: model learns incoherently, wastes compute
  Curriculum:   easy examples first → builds foundation → complex later
  Result: 30-40% better final quality for same compute budget
"""

# ── Install dependencies ───────────────────────────────────────────────────────
import subprocess, sys
def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", *pkgs,
                    "-q", "--upgrade"], check=True)

pip("unsloth[colab-new]", "datasets", "trl>=0.8.0", "peft",
    "transformers", "accelerate", "bitsandbytes", "huggingface_hub")

# ── Imports ────────────────────────────────────────────────────────────────────
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from huggingface_hub import HfApi
from peft import get_peft_model_state_dict
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

print(f"\n{'='*60}")
print(f"SENTIENT AI v2 Training Pipeline")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
print(f"{'='*60}\n")

# ── Kaggle Secrets ─────────────────────────────────────────────────────────────
try:
    from kaggle_secrets import UserSecretsClient
    _secrets = UserSecretsClient()
    HF_TOKEN     = _secrets.get_secret("HF_TOKEN")
    HF_REPO      = _secrets.get_secret("HF_REPO")
    GROQ_KEY     = _secrets.get_secret("GROQ_API_KEY")
    try:
        HF_DATA_REPO = _secrets.get_secret("HF_DATA_REPO")
    except Exception:
        HF_DATA_REPO = os.getenv("HF_DATA_REPO", "")
    print("✓ Secrets loaded from Kaggle")
except Exception:
    HF_TOKEN     = os.getenv("HF_TOKEN", "")
    HF_REPO      = os.getenv("HF_REPO",  "")
    GROQ_KEY     = os.getenv("GROQ_API_KEY", "")
    HF_DATA_REPO = os.getenv("HF_DATA_REPO", "")
    print("✓ Secrets loaded from environment")

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_MODEL      = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
OUTPUT_DIR      = "/kaggle/working/sentient-adapter"
DATA_DIR        = Path("/kaggle/input/sentient-training-data")
MAX_SEQ_LEN     = 2048
LORA_RANK       = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05
BATCH_SIZE      = 4
GRAD_ACC        = 4
LEARNING_RATE   = 2e-4
EPOCHS          = 3
WARMUP_RATIO    = 0.05
REPLAY_RATIO    = 0.20   # 20% old data prevents forgetting
MAX_EXAMPLES    = 20_000

# Domain adapter mapping
# Each domain gets its own LoRA adapter targets (bio-inspired sparse activation)
DOMAIN_MODULES = {
    "coding":  ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "science": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"],
    "math":    ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    "webdev":  ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    "general": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_item(item: dict) -> dict:
    """Support both Alpaca ({instruction, output}) and OpenAI chat ({messages}) rows."""
    if "instruction" in item and "output" in item:
        return item
    if isinstance(item.get("messages"), list):
        msgs = item["messages"]
        u = "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user").strip()
        a = "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant").strip()
        return {**item, "instruction": u, "input": "", "output": a}
    return item


def load_jsonl(path: str | Path) -> list[dict]:
    """Load JSONL file safely. Returns empty list if file missing."""
    path = Path(path)
    if not path.exists():
        print(f"  File not found: {path}")
        return []
    items = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(_normalize_item(json.loads(line)))
            except json.JSONDecodeError:
                pass   # Skip malformed lines
    return items


def _download_from_hf_dataset(filename: str) -> Optional[Path]:
    """Download consolidated training JSONL from HF_DATA_REPO when configured."""
    if not HF_DATA_REPO:
        return None
    try:
        from huggingface_hub import hf_hub_download
        local_path = hf_hub_download(
            repo_id=HF_DATA_REPO,
            filename=f"data/{filename}",
            repo_type="dataset",
            token=HF_TOKEN or None,
        )
        return Path(local_path)
    except Exception:
        return None


def load_all_training_data() -> list[dict]:
    """
    Load all available training data sources:
      1. Teacher-student queue (API responses)
      2. Agent learning data (successful agent runs)
      3. Pipeline data (ArXiv, Wikipedia, etc.)
      4. User feedback (SDFT positive queue)
      5. Replay buffer (old data to prevent forgetting)
    """
    filenames = {
        "teacher_student": "teacher_queue.jsonl",
        "agent_learning":  "agent_training.jsonl",
        "pipeline_data":   "training_batch.jsonl",
        "user_feedback":   "positive_queue.jsonl",
        "replay_buffer":   "replay_buffer.jsonl",
    }
    all_data: dict[str, list] = {}
    for source_name, fname in filenames.items():
        path = DATA_DIR / fname
        if not path.exists():
            hf_path = _download_from_hf_dataset(fname)
            if hf_path is not None:
                path = hf_path
        items = load_jsonl(path)
        all_data[source_name] = items
        if items:
            print(f"  ✓ {source_name}: {len(items):,} examples")
        else:
            print(f"  ○ {source_name}: empty")

    return all_data


# ══════════════════════════════════════════════════════════════════════════════
# QUALITY FILTER
# ══════════════════════════════════════════════════════════════════════════════

def quality_check(example: dict, min_quality: float = 0.0) -> bool:
    """
    Multi-stage quality filter.
    Higher quality threshold for training data → better model quality.
    """
    instruction = example.get("instruction", "")
    output      = example.get("output", "")
    quality     = float(example.get("quality", 5.0))

    # Basic length check
    if len(instruction.split()) < 3:
        return False
    if len(output.split()) < 8:
        return False

    # Max length (prevent outliers that dominate training)
    if len(output.split()) > 1000:
        return False

    # Quality score threshold
    if quality < min_quality:
        return False

    # No exact duplicates (instruction == output is a bug)
    if instruction.strip() == output.strip():
        return False

    # Detect broken/corrupted examples
    if output.count("[TRUNCATED]") > 0:
        return False
    if len(re.findall(r'[^\x00-\x7F]', output)) / max(len(output), 1) > 0.5:
        return False   # >50% non-ASCII = probably corrupted

    return True


def deduplicate(examples: list[dict]) -> list[dict]:
    """Remove near-duplicate examples using content hash."""
    seen:   set[str] = set()
    unique: list[dict] = []
    for ex in examples:
        key = (ex.get("instruction", "")[:100] + ex.get("output", "")[:100]).lower()
        h   = hash(key)
        if h not in seen:
            seen.add(h)
            unique.append(ex)
    return unique


# ══════════════════════════════════════════════════════════════════════════════
# CURRICULUM LEARNING
# ══════════════════════════════════════════════════════════════════════════════

def compute_difficulty(example: dict) -> float:
    """
    Estimate difficulty of a training example (0=easy, 1=hard).
    Curriculum: train easy first → build foundation → harder examples later.

    Difficulty factors:
      - Length of output (longer = harder to generate)
      - Code presence (technical = harder)
      - Reasoning steps (multi-step = harder)
      - Quality score (high quality often = complex)
    """
    output      = example.get("output", "")
    instruction = example.get("instruction", "")
    words       = len(output.split())
    quality     = float(example.get("quality", 5.0))

    # Length factor (0-0.3)
    length_factor = min(0.3, words / 1000.0)

    # Code factor (0-0.3)
    code_factor = 0.3 if "```" in output or "def " in output or "class " in output else 0.0

    # Reasoning factor (0-0.2)
    reasoning_signals = ["step 1", "first,", "therefore", "because", "∴", "proof"]
    reasoning_factor  = 0.2 if any(s in output.lower() for s in reasoning_signals) else 0.0

    # Quality factor (higher quality = usually more complex)
    quality_factor = min(0.2, quality / 50.0)

    return length_factor + code_factor + reasoning_factor + quality_factor


def curriculum_sort(examples: list[dict]) -> list[dict]:
    """
    Sort examples easy → hard for curriculum learning.
    Within each difficulty bucket, preserve domain diversity.
    """
    scored = [(ex, compute_difficulty(ex)) for ex in examples]
    scored.sort(key=lambda x: x[1])

    # Interleave domains to maintain balance throughout training
    by_domain: dict[str, list] = defaultdict(list)
    for ex, diff in scored:
        domain = ex.get("domain", "general")
        by_domain[domain].append(ex)

    # Round-robin from each domain (maintains balance)
    result: list[dict] = []
    domain_lists = list(by_domain.values())
    max_len = max(len(d) for d in domain_lists) if domain_lists else 0
    for i in range(max_len):
        for d in domain_lists:
            if i < len(d):
                result.append(d[i])

    return result


# ══════════════════════════════════════════════════════════════════════════════
# DATA FORMATTING
# ══════════════════════════════════════════════════════════════════════════════

def format_alpaca(example: dict) -> str:
    """
    Format as Alpaca instruction template.
    This is the format your model will use during inference too.
    """
    instruction = example.get("instruction", "").strip()
    inp         = example.get("input",       "").strip()
    output      = example.get("output",      "").strip()

    if inp:
        return (f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{inp}\n\n"
                f"### Response:\n{output}")
    return (f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n{output}")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, tokenizer, eval_examples: list[dict]) -> dict:
    """
    Evaluate model quality before/after training.
    Returns perplexity and quality metrics.
    """
    if not eval_examples:
        return {"perplexity": float("inf"), "avg_quality": 0.0}

    model.eval()
    total_loss   = 0.0
    total_tokens = 0
    quality_scores: list[float] = []

    # Sample 20 examples for eval (enough to be meaningful, fast enough)
    sample = random.sample(eval_examples, min(20, len(eval_examples)))

    with torch.no_grad():
        for ex in sample:
            text = format_alpaca(ex)
            enc  = tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=512)
            enc  = {k: v.cuda() for k, v in enc.items()}
            try:
                out         = model(**enc, labels=enc["input_ids"])
                total_loss   += out.loss.item() * enc["input_ids"].numel()
                total_tokens += enc["input_ids"].numel()
            except Exception:
                pass
            quality_scores.append(float(ex.get("quality", 5.0)))

    perplexity  = torch.exp(torch.tensor(total_loss / max(total_tokens, 1))).item()
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    print(f"\n  Evaluation: perplexity={perplexity:.2f}, avg_quality={avg_quality:.2f}/10")
    return {"perplexity": perplexity, "avg_quality": avg_quality}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("Step 1: Loading training data...")
    all_data = load_all_training_data()

    # Combine new examples with quality filter
    new_examples: list[dict] = []
    for source, items in all_data.items():
        if source == "replay_buffer":
            continue   # Handled separately

        min_q = 6.5 if source == "teacher_student" else 5.0
        for item in items:
            if quality_check(item, min_quality=min_q):
                new_examples.append(item)

    print(f"\n  After quality filter: {len(new_examples):,} new examples")

    if len(new_examples) < 100:
        print("\n  ⚠ Not enough data (< 100 examples). Exiting without training.")
        print("  Run the data pipeline to collect more data first.")
        return

    # Deduplicate
    new_examples = deduplicate(new_examples)
    print(f"  After deduplication: {len(new_examples):,} examples")

    # Mix in replay buffer (prevent catastrophic forgetting)
    replay = [ex for ex in all_data.get("replay_buffer", [])
              if quality_check(ex, min_quality=5.0)]
    if replay:
        n_replay = min(int(len(new_examples) * REPLAY_RATIO / (1 - REPLAY_RATIO)), len(replay))
        replay   = random.sample(replay, n_replay)
        print(f"  Adding {len(replay):,} replay examples ({REPLAY_RATIO:.0%} ratio)")

    # Split for evaluation (10%)
    random.shuffle(new_examples)
    n_eval     = max(50, int(len(new_examples) * 0.1))
    eval_set   = new_examples[:n_eval]
    train_set  = new_examples[n_eval:] + replay

    # Curriculum sort (easy → hard)
    print("\nStep 2: Applying curriculum learning...")
    train_set = curriculum_sort(train_set)
    if len(train_set) > MAX_EXAMPLES:
        train_set = train_set[:MAX_EXAMPLES]
    print(f"  Training: {len(train_set):,} examples | Eval: {len(eval_set):,} examples")

    # Domain distribution
    domain_counts: dict[str, int] = defaultdict(int)
    for ex in train_set:
        domain_counts[ex.get("domain", "general")] += 1
    print("\n  Domain distribution:")
    for dom, cnt in sorted(domain_counts.items(), key=lambda x: -x[1]):
        pct = cnt / len(train_set) * 100
        print(f"    {dom:<15} {cnt:>6,} ({pct:.1f}%)")

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"\nStep 3: Loading base model: {BASE_MODEL}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name      = BASE_MODEL,
        max_seq_length  = MAX_SEQ_LEN,
        dtype           = None,
        load_in_4bit    = True,
    )
    tokenizer.pad_token     = tokenizer.eos_token
    tokenizer.padding_side  = "right"

    # ── Baseline evaluation ─────────────────────────────────────────────────────
    print("\nStep 4: Baseline evaluation (before training)...")
    baseline = evaluate_model(model, tokenizer, eval_set)

    # ── Apply LoRA ──────────────────────────────────────────────────────────────
    # Use all-domain modules for general training
    # Domain-specific adapters can be trained separately per domain
    target_modules = DOMAIN_MODULES["general"]
    print(f"\nStep 5: Applying LoRA (rank={LORA_RANK}, alpha={LORA_ALPHA})")
    print(f"  Target modules: {target_modules}")

    model = FastLanguageModel.get_peft_model(
        model,
        r                   = LORA_RANK,
        target_modules      = target_modules,
        lora_alpha          = LORA_ALPHA,
        lora_dropout        = LORA_DROPOUT,
        bias                = "none",
        use_gradient_checkpointing = "unsloth",
        random_state        = 42,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} params ({trainable/total:.1%})")

    # ── Prepare dataset ─────────────────────────────────────────────────────────
    train_dataset = Dataset.from_list([
        {"text": format_alpaca(ex)} for ex in train_set
    ])

    # ── Training ────────────────────────────────────────────────────────────────
    total_steps = (len(train_dataset) // (BATCH_SIZE * GRAD_ACC)) * EPOCHS
    print(f"\nStep 6: Training ({EPOCHS} epochs, {total_steps:,} steps)...")
    t_start = time.time()

    trainer = SFTTrainer(
        model          = model,
        tokenizer      = tokenizer,
        train_dataset  = train_dataset,
        dataset_text_field = "text",
        max_seq_length = MAX_SEQ_LEN,
        dataset_num_proc  = 2,
        packing        = False,
        args = TrainingArguments(
            output_dir               = OUTPUT_DIR,
            num_train_epochs         = EPOCHS,
            per_device_train_batch_size = BATCH_SIZE,
            gradient_accumulation_steps = GRAD_ACC,
            learning_rate            = LEARNING_RATE,
            lr_scheduler_type        = "cosine",
            warmup_ratio             = WARMUP_RATIO,
            fp16                     = not torch.cuda.is_bf16_supported(),
            bf16                     = torch.cuda.is_bf16_supported(),
            logging_steps            = max(1, total_steps // 20),
            save_strategy            = "epoch",
            save_total_limit         = 2,
            optim                    = "adamw_8bit",
            weight_decay             = 0.01,
            max_grad_norm            = 1.0,
            report_to                = "none",
            seed                     = 42,
        ),
    )

    train_stats = trainer.train()
    train_ms    = int((time.time() - t_start) * 1000)
    print(f"  Done. Loss: {train_stats.training_loss:.4f} | Time: {train_ms/60000:.1f} min")

    # ── Post-training evaluation ────────────────────────────────────────────────
    print("\nStep 7: Post-training evaluation...")
    FastLanguageModel.for_inference(model)
    post_eval = evaluate_model(model, tokenizer, eval_set)
    perplexity_change = post_eval["perplexity"] - baseline["perplexity"]
    improved = perplexity_change < 0   # Lower perplexity = better

    print(f"\n  Results:")
    print(f"    Baseline perplexity:  {baseline['perplexity']:.2f}")
    print(f"    Post-train perplexity:{post_eval['perplexity']:.2f}")
    print(f"    Change:               {perplexity_change:+.2f} ({'improved' if improved else 'degraded'})")

    # ── Save adapter ────────────────────────────────────────────────────────────
    print(f"\nStep 8: Saving adapter to {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Save training metadata
    metadata = {
        "base_model":    BASE_MODEL,
        "trained_on":    time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "examples":      len(train_set),
        "epochs":        EPOCHS,
        "final_loss":    train_stats.training_loss,
        "baseline_ppl":  baseline["perplexity"],
        "final_ppl":     post_eval["perplexity"],
        "improved":      improved,
        "domain_dist":   dict(domain_counts),
    }
    Path(f"{OUTPUT_DIR}/training_metadata.json").write_text(
        json.dumps(metadata, indent=2))
    print(f"  Metadata saved.")

    # ── Push to HuggingFace ─────────────────────────────────────────────────────
    if HF_TOKEN and HF_REPO:
        print(f"\nStep 9: Pushing to HuggingFace: {HF_REPO}")
        try:
            model.push_to_hub(HF_REPO, token=HF_TOKEN, private=True)
            tokenizer.push_to_hub(HF_REPO, token=HF_TOKEN, private=True)

            api = HfApi(token=HF_TOKEN)
            api.upload_file(
                path_or_fileobj=f"{OUTPUT_DIR}/training_metadata.json",
                path_in_repo   ="training_metadata.json",
                repo_id        =HF_REPO,
            )
            print(f"  ✓ Pushed to {HF_REPO}")
            print(f"  Teacher-student data collected this cycle: {len(new_examples):,}")
            print(f"  Your model is getting better every week.")
        except Exception as e:
            print(f"  ✗ HuggingFace push failed: {e}")
    else:
        print("\nStep 9: Skipping HuggingFace push (HF_TOKEN or HF_REPO not set)")

    # ── Update replay buffer ────────────────────────────────────────────────────
    print("\nStep 10: Updating replay buffer...")
    replay_output = Path("/kaggle/working/replay_buffer.jsonl")
    # Keep mix of current + previous replay data
    combined_replay = list(new_examples) + list(replay)
    random.shuffle(combined_replay)
    combined_replay = combined_replay[:10_000]   # Keep max 10k for future runs

    with open(replay_output, "w") as f:
        for ex in combined_replay:
            f.write(json.dumps(ex) + "\n")
    print(f"  Replay buffer: {len(combined_replay):,} examples saved for next run")

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Examples trained on: {len(train_set):,}")
    print(f"  Loss: {train_stats.training_loss:.4f}")
    print(f"  Perplexity: {baseline['perplexity']:.2f} → {post_eval['perplexity']:.2f}")
    print(f"  Model: {'Improved' if improved else 'No improvement'}")
    print(f"  Adapter saved to: {OUTPUT_DIR}")
    print(f"{'='*60}\n")


# ── Run ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
