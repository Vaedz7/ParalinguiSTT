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

Test split: 1,644 clips, plus 300 clean LibriSpeech clips where any tag is a
false positive. "Neutral" counts as no tag. Thresholds were tuned on validation
data, never on test data.

| | Original Layer 1 | **Retrained Layer 1** | Original Layer 1+2 |
|---|---:|---:|---:|
| Mean F1, five common tags | 0.66 | **0.68** | 0.60 |
| Clean clips wrongly tagged (target below 5%) | 42% | **2.3%** | 87% |
| Word error rate (base Whisper: 27.1%) | 21.5% | **20.4%** | 34.3% |

The retrain removed "neutral" tags from the training text and added 3,000
clean-speech clips with no tags. Per-tag scores are in
`results/v2_comparison.md`. COUGH got worse (0.51 to 0.31, 29 test examples).

The false-tag figure comes from read audiobook speech, the same kind of audio as
the added clips, so expect more false tags on a live microphone.

The demo uses the retrained model for Layer 1. Its Layer 1+2 column keeps the
original encoder, which the classifier was trained on.

## Limitations

- Layer 1+2 has not been retrained and still tags most clean speech.
- No training data for sigh, pause, flat, cry, gasp or throat clear.
- The encoder was partly trained, although the design called for it to be frozen.
- The train/test split is by clip, not by speaker.

## Training

`pip install -r requirements.txt`, then see `data/download_datasets.py`,
`data/build_training_set.py`, `model/train.py`, `model/classifier_head.py` and
`eval/run_full_eval.py`. Tests: `pytest tests/`.
