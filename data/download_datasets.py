"""
Downloads the four source datasets into data/raw/.

Nothing in this file runs automatically — it's a CLI, run explicitly by the
user:

    python -m data.download_datasets --dataset nvspeech
    python -m data.download_datasets --all

Verified against the live HF Hub (September 2026) before this file was
written — see README.md's "Datasets" section for how each ID was confirmed
and what its actual schema looks like:

  - nvspeech        -> amphion/Emilia-NV. This is the *automatically*
                       annotated 174k-utterance / 573h NVSpeech release, not
                       the smaller 48,430-utterance manually annotated
                       subset described in the NVSpeech paper (that subset
                       isn't separately published on the Hub at time of
                       writing) — subsampling still applies per config.yaml.
                       **Gated**: requires accepting the dataset's license on
                       huggingface.co in your own account, then
                       `huggingface-cli login` locally, before this will
                       download. Nothing here can do that click-through for
                       you.
  - nonverbaltts    -> deepvk/NonverbalTTS. Ungated. Non-verbal events are
                       emoji annotations embedded in the `Result` text field
                       (see data/build_training_set.py's emoji map), not a
                       separate word-index event list.
  - iemocap         -> AbstractTTS/IEMOCAP. Ungated community re-release with
                       both a `transcription` and a `major_emotion` column
                       (the original USC IEMOCAP requires a separate
                       registration at sail.usc.edu and isn't used here).
  - meld            -> ajyy/MELD_audio. Its dataset card describes a custom
                       loading script, which HF's `datasets` library will
                       refuse to run unless `trust_remote_code=True` is
                       passed — that means executing third-party Python code
                       from that repo. This script does NOT set that flag by
                       default; MELD is skipped with a clear message unless
                       you pass --allow-remote-code after reviewing that
                       repo's script yourself.
  - librispeech_clean_subset -> librispeech_asr, config "clean",
                       split "test.clean". Ungated.
"""
from __future__ import annotations

import argparse
import os

import yaml

HF_DATASET_IDS = {
    "nvspeech": "amphion/Emilia-NV",
    "nonverbaltts": "deepvk/NonverbalTTS",
    "iemocap": "AbstractTTS/IEMOCAP",
    "meld": "ajyy/MELD_audio",
    "librispeech_clean_subset": "openslr/librispeech_asr",
}
REQUIRES_REMOTE_CODE = {"meld"}
GATED = {"nvspeech"}


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def download_one(name: str, raw_dir: str, allow_remote_code: bool) -> bool:
    from datasets import load_dataset

    hf_id = HF_DATASET_IDS[name]
    out_dir = os.path.join(raw_dir, name)

    if name in REQUIRES_REMOTE_CODE and not allow_remote_code:
        print(
            f"SKIPPING {name!r} ({hf_id}): its HF loading script requires "
            "trust_remote_code=True (executes that repo's Python at load "
            "time). Re-run with --allow-remote-code once you've reviewed "
            f"https://huggingface.co/datasets/{hf_id} yourself."
        )
        return False

    os.makedirs(out_dir, exist_ok=True)
    print(f"Downloading {name!r} ({hf_id}) -> {out_dir} ...")

    try:
        if name == "librispeech_clean_subset":
            # openslr/librispeech_asr names this split "test" (not
            # "test.clean" like the old unnamespaced librispeech_asr repo) —
            # confirmed from the error the first attempt raised, which
            # listed the real split names.
            ds = load_dataset(hf_id, "clean", split="test", trust_remote_code=allow_remote_code)
        else:
            ds = load_dataset(hf_id, trust_remote_code=allow_remote_code)
    except Exception as e:
        if name in GATED:
            print(
                f"FAILED to download {name!r} ({hf_id}): {e}\n"
                f"This dataset is gated — accept its license at "
                f"https://huggingface.co/datasets/{hf_id} while logged into "
                "your own HF account, then run `huggingface-cli login` "
                "locally, and retry."
            )
        else:
            print(f"FAILED to download {name!r} ({hf_id}): {e}")
        return False

    ds.save_to_disk(out_dir)
    print(f"Saved {name!r} to {out_dir}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(HF_DATASET_IDS.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--allow-remote-code", action="store_true",
        help="permit trust_remote_code=True for datasets that need it (currently: meld)",
    )
    args = parser.parse_args()

    if not args.dataset and not args.all:
        parser.error("pass --dataset <name> or --all")

    cfg = load_config(args.config)
    raw_dir = cfg["data"]["raw_dir"]
    os.makedirs(raw_dir, exist_ok=True)

    names = list(HF_DATASET_IDS.keys()) if args.all else [args.dataset]
    results = {name: download_one(name, raw_dir, args.allow_remote_code) for name in names}

    print("\n=== Download summary ===")
    for name, ok in results.items():
        print(f"{name:30s} {'OK' if ok else 'SKIPPED/FAILED'}")


if __name__ == "__main__":
    main()
