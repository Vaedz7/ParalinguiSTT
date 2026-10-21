"""
LoRA fine-tuning of Whisper on MPS.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python -m model.train --subsample   # validate the pipeline first
    PYTORCH_ENABLE_MPS_FALLBACK=1 python -m model.train --full        # overnight, final checkpoint

The env var above must be set before `torch` is imported anywhere in the
process (not just here) — a handful of ops used in audio preprocessing and
generation aren't implemented on MPS yet and need to fall back to CPU rather
than crash. This script sets it defensively at the top in case it's launched
without the env var already exported, but exporting it in the shell before
running (as in the commands above) is the reliable way, since some
dependencies import torch as a side effect of their own import.
"""
from __future__ import annotations

import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse

import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_device(preferred: str):
    import torch

    if preferred == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    print(f"WARNING: requested device {preferred!r} unavailable, falling back to cpu")
    return torch.device("cpu")


def build_lora_model(model, lora_cfg: dict):
    from peft import LoraConfig, get_peft_model

    if lora_cfg.get("encoder_frozen", True):
        for param in model.model.encoder.parameters():
            param.requires_grad = False

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        # Whisper ties decoder.embed_tokens and proj_out to one weight
        # matrix (verified: openai/whisper-small has tie_word_embeddings=True
        # and proj_out.weight IS embed_tokens.weight). LoRA's attention-only
        # target_modules never touches that matrix, so after
        # resize_token_embeddings the newly-added tag tokens' rows stay at
        # their random init for the whole run — the model can never learn to
        # emit them no matter how well the rest of the loss converges (this
        # is exactly what happened: F1 was 0.0 on every category across all
        # 3 epochs of the first training run despite train loss dropping
        # normally). modules_to_save fully fine-tunes these two named
        # modules instead of leaving them frozen; peft clones each into an
        # independently-trainable copy, which breaks the hard tie but is the
        # standard fix for vocab-expansion + LoRA.
        modules_to_save=["embed_tokens", "proj_out"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


class TaggedSpeechDataset:
    """Loads a build_training_set.py jsonl split. Reads audio and tokenizes
    the tagged target text lazily in __getitem__ so the full dataset never
    needs to be held as decoded waveforms in memory at once.
    """

    def __init__(self, jsonl_path: str, processor):
        self.processor = processor
        self.rows = []
        with open(jsonl_path) as f:
            for line in f:
                self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        from data.audio_preprocessing import extract_log_mel, load_audio, pad_or_reject

        row = self.rows[idx]
        waveform = pad_or_reject(load_audio(row["audio_path"]))
        input_features = extract_log_mel(waveform, self.processor.feature_extractor)
        labels = self.processor.tokenizer(row["tagged_text"]).input_ids
        return {"input_features": input_features, "labels": labels}


def collate_fn(batch, pad_token_id: int):
    import numpy as np
    import torch

    input_features = torch.tensor(np.stack([b["input_features"] for b in batch]), dtype=torch.float32)

    max_len = max(len(b["labels"]) for b in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : len(b["labels"])] = torch.tensor(b["labels"], dtype=torch.long)

    return {"input_features": input_features, "labels": labels}


def benchmark_one_step(model, loader, device, steps: int = 1) -> float:
    """Measures wall-clock seconds/step on real batches, per the project's
    "benchmark first" requirement — never estimate MPS throughput, measure
    it. Returns average seconds/step.
    """
    import torch

    model.train()
    times = []
    it = iter(loader)
    for _ in range(steps):
        batch = next(it)
        batch = {k: v.to(device) for k, v in batch.items()}
        start = time.time()
        out = model(**batch)
        out.loss.backward()
        model.zero_grad()
        if device.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - start)
    return sum(times) / len(times)


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader

    from eval.compute_tag_f1 import avg_f1_over_min_support, compute_tag_f1
    from model.inference import infer
    from model.tokenizer_setup import setup_tokenizer_and_model
    from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS

    cfg = load_config(args.config)
    device = get_device(cfg["model"]["device"])
    print(f"Using device: {device}")

    processor, model = setup_tokenizer_and_model(cfg["model"]["base_model"])
    model = build_lora_model(model, cfg["lora"])
    model.to(device)

    tag = "subsample" if args.subsample else "full"
    train_path = os.path.join(cfg["data"]["processed_dir"], f"train_{tag}.jsonl")
    val_path = os.path.join(cfg["data"]["processed_dir"], f"val_{tag}.jsonl")

    train_ds = TaggedSpeechDataset(train_path, processor)
    val_ds = TaggedSpeechDataset(val_path, processor)
    if args.limit_train:
        train_ds.rows = train_ds.rows[: args.limit_train]
    if args.limit_val:
        val_ds.rows = val_ds.rows[: args.limit_val]

    pad_id = processor.tokenizer.pad_token_id
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["eval_batch_size"],
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id),
    )

    # --- Benchmark first, per the spec: measure before committing. ---
    step_seconds = benchmark_one_step(model, train_loader, device, steps=cfg["training"]["benchmark_steps"])
    steps_per_epoch = max(1, len(train_ds) // cfg["training"]["batch_size"])
    epoch_hours = step_seconds * steps_per_epoch / 3600
    print(f"Benchmark: {step_seconds:.3f}s/step -> ~{epoch_hours:.2f}h/epoch on {len(train_ds)} examples")
    if args.benchmark_only:
        print("--benchmark-only: stopping after the benchmark, no training performed.")
        return
    if epoch_hours > cfg["training"]["max_epoch_hours_before_subsample"] and not args.subsample:
        print(
            f"Projected epoch time ({epoch_hours:.2f}h) exceeds "
            f"{cfg['training']['max_epoch_hours_before_subsample']}h. Re-run with --subsample "
            "for local iteration, or reduce data/local_iteration_subsample_size before the full run."
        )
        if not args.ignore_benchmark:
            return

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=cfg["training"]["learning_rate"]
    )

    os.makedirs(cfg["paths"]["checkpoints_dir"], exist_ok=True)
    best_score = -1.0
    all_tag_categories = NONVERBAL_TAGS + [f"EMOTION:{e}" for e in EMOTION_TAGS]

    num_epochs = args.epochs if args.epochs is not None else cfg["training"]["num_epochs"]
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / cfg["training"]["gradient_accumulation_steps"]
            loss.backward()
            running_loss += out.loss.item()
            if (step + 1) % cfg["training"]["gradient_accumulation_steps"] == 0:
                optimizer.step()
                optimizer.zero_grad()
        print(f"Epoch {epoch}: train loss {running_loss / max(1, len(train_loader)):.4f}")

        # Per-epoch checkpoint selection by per-tag F1, min-200-support
        # categories only (see config.yaml training.select_checkpoint_by).
        # Generation is far slower than a training step and this runs
        # example-by-example, so it's capped to checkpoint_val_max_examples
        # for per-epoch signal; eval/compute_tag_f1.py's final test-set
        # scoring (run separately, once, after training) is uncapped.
        model.eval()
        val_cap = cfg["training"]["checkpoint_val_max_examples"]
        val_subset = val_ds.rows if val_cap is None else val_ds.rows[:val_cap]
        preds, refs = [], []
        with torch.no_grad():
            for row in val_subset:
                from data.audio_preprocessing import load_audio

                waveform = load_audio(row["audio_path"])
                result = infer(processor, model, waveform, device, confidence_threshold=0.0)
                preds.append(result.raw_text)
                refs.append(row["tagged_text"])

        f1_by_cat = compute_tag_f1(preds, refs, all_tag_categories)
        score = avg_f1_over_min_support(f1_by_cat, cfg["data"]["min_examples_per_category"])
        print(f"Epoch {epoch}: val tag-F1 (min-support avg) = {score:.4f}")

        epoch_dir = os.path.join(cfg["paths"]["checkpoints_dir"], f"epoch_{epoch}")
        model.save_pretrained(epoch_dir)
        processor.save_pretrained(epoch_dir)

        if score > best_score:
            best_score = score
            model.save_pretrained(cfg["paths"]["lora_adapter_dir"])
            processor.save_pretrained(cfg["paths"]["lora_adapter_dir"])
            print(f"New best checkpoint (score={score:.4f}) saved to {cfg['paths']['lora_adapter_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subsample", action="store_true")
    group.add_argument("--full", action="store_true")
    parser.add_argument(
        "--ignore-benchmark", action="store_true",
        help="proceed with --full even if the benchmark projects >max_epoch_hours_before_subsample",
    )
    parser.add_argument(
        "--benchmark-only", action="store_true",
        help="run the one-step benchmark and print the epoch-time projection, then exit without training",
    )
    parser.add_argument("--limit-train", type=int, default=None, help="truncate train set (smoke testing)")
    parser.add_argument("--limit-val", type=int, default=None, help="truncate val set (smoke testing)")
    parser.add_argument("--epochs", type=int, default=None, help="override config.yaml training.num_epochs")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
