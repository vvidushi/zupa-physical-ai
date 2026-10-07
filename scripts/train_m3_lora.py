"""Train the Model 3 VLM: Qwen2.5-VL + LoRA on BiFold DSL pairs. WORKFLOW §4.3.3.

Two modes:

  --dry-run : build + validate the SFT dataset from data/processed/dsl, write
              data/processed/dsl/m3_sft.jsonl, print counts and a sample. No
              torch / transformers needed — use this to confirm the plumbing
              and inspect supervision before spending GPU hours.

  (default) : the real run — lazily import torch/transformers/peft, load the
              base VLM, attach a LoRA adapter, and SFT on the examples. Raises a
              clear message if the deps or the base weights are missing.

Offline/zero-update: the LoRA adapter is fit here, *before* testing. At
inference (`VLMSubgoalEmitter`) it is frozen — a forward pass only — so Model 3
stays zero-update on the held-out procedures.

Usage:
    python scripts/train_m3_lora.py --dry-run
    python scripts/train_m3_lora.py --model Qwen/Qwen2.5-VL-7B-Instruct --epochs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from zupa.models.m3_hier.vlm_dataset import build_examples, write_sft_jsonl  # noqa: E402

SFT_OUT = REPO_ROOT / "data" / "processed" / "dsl" / "m3_sft.jsonl"
ADAPTER_OUT = REPO_ROOT / "checkpoints" / "m3_lora"

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

# LoRA hyperparameters (starting point; tune against held-out parse accuracy).
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])


def do_dry_run(split: str) -> int:
    examples = build_examples(split)  # validates every target
    write_sft_jsonl(examples, SFT_OUT)
    print(f"[dry-run] {len(examples)} SFT examples -> {SFT_OUT.relative_to(REPO_ROOT)}")
    if examples:
        ex = examples[0]
        print(f"  sample segment: {ex['segment']}")
        print(f"  sample target : {ex['target']}")
    print(f"  LoRA config   : {LORA}")
    print("  (text-only; attach frames via build_examples(frames_for=...) for the VL channel)")
    return 0


def do_train(args: argparse.Namespace) -> int:
    try:
        import torch  # noqa: F401
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoProcessor,
            Trainer,
            TrainingArguments,
        )
        from transformers import AutoModelForVision2Seq
    except ImportError as e:
        print(
            f"ERROR: training deps missing ({e}). Install torch, transformers, "
            "peft, datasets (see environment.yml), then re-run. Use --dry-run to "
            "build/validate the dataset without them.",
            file=sys.stderr,
        )
        return 2

    examples = build_examples(args.split)
    if not examples:
        print("ERROR: no examples. Run scripts/ingest_bifold.py first.", file=sys.stderr)
        return 2
    write_sft_jsonl(examples, SFT_OUT)

    # NOTE: this wires the standard HF+PEFT path. The vision channel (attaching
    # frames per segment via the processor) is the remaining integration step;
    # see vlm_dataset.frames_for. Text-only SFT validates the loop meanwhile.
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype="auto")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.print_trainable_parameters()

    def _format(ex: dict) -> dict:
        text = f"{ex['prompt']}\n{ex['target']}"
        enc = processor.tokenizer(text, truncation=True, max_length=512)
        enc["labels"] = enc["input_ids"].copy()
        return enc

    ds = Dataset.from_list(examples).map(_format, remove_columns=["segment", "prompt", "target"])

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ADAPTER_OUT),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            logging_steps=10,
            save_strategy="epoch",
            report_to=[],
        ),
        train_dataset=ds,
    )
    trainer.train()
    model.save_pretrained(ADAPTER_OUT)
    print(f"saved LoRA adapter -> {ADAPTER_OUT.relative_to(REPO_ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="train")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    return do_dry_run(args.split) if args.dry_run else do_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
