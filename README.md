# ParalinguiSTT

Speech-to-text that keeps how something was said: emotion and non-speech sounds
appear as tags in the transcript, and a rule engine turns them into readable text.

## Run the web demo on a PC

Needs Python 3.11, Git with Git LFS, about 8 GB of RAM and 4 GB of disk. An
NVIDIA GPU is used if present; CPU also works, more slowly.

```bash
git lfs install
git clone https://github.com/Vaedz7/ParalinguiSTT.git
cd ParalinguiSTT
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-demo.txt
$env:PYTHONUTF8=1
python -m demo.app
```

macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo.txt
python -m demo.app
```

Open http://localhost:7860. The first start downloads `openai/whisper-small`
(about 1 GB).

- **NVIDIA GPU:** before the requirements, install the CUDA build of `torch`
  using the command from the selector on pytorch.org.
- **PowerShell blocks activation:** run
  `Set-ExecutionPolicy -Scope Process RemoteSigned` first.
- **Other devices on your network:** set `DEMO_HOST=0.0.0.0` (PowerShell:
  `$env:DEMO_HOST="0.0.0.0"`) and open `http://<PC address>:7860`. There is no
  password, so use a trusted network. Upload files there; browsers block the
  microphone over plain http.
- **Example clips:** copy WAV files into `demo/examples/` to get one-click
  examples. Dataset audio is not stored in this repository.

## Results

1,644 test clips, plus 300 clean clips where any tag is a false positive.

| | Layer 1 (t=0.3) | Layer 1+2 (t=0.25) | Layer 1+2 (t=0.95) |
|---|---:|---:|---:|
| Mean F1, five common tags | 0.66 | 0.61 | 0.13 |
| Clean clips wrongly tagged (target below 5%) | 100% | 100% | 3.3% |

Word error rate: base Whisper 27.1%, Layer 1 21.5%. Details are in `results/`.

## Limitations

- No setting gives both useful tagging and under 5% false tags.
- No training data for sigh, pause, flat, cry, gasp or throat clear.
- The encoder was partly trained, although the design called for it to be frozen.
- The train/test split is by clip, not by speaker.

## Training

`pip install -r requirements.txt`, then see `data/download_datasets.py`,
`data/build_training_set.py`, `model/train.py`, `model/classifier_head.py` and
`eval/run_full_eval.py`. Tests: `pytest tests/`.
