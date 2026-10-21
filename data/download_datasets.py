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
