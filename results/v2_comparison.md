# Before and After the Retrain

Neutral means no tag. Thresholds tuned on validation + dev control; numbers below are on the test set and the test control set.

| model | threshold chosen for | t | tag score (mean F1, common tags) | clean clips wrongly tagged | WER |
|---|---|---:|---:|---:|---:|
| Layer 1 (original) | best tag score | 0.15 | 0.658 | 42.0% | 0.2154 |
| Layer 1 (retrained) | best tag score | 0.4 | 0.679 | 2.3% | 0.2038 |
| Layer 1 (retrained) | under 5% on clean speech | 0.4 | 0.679 | 2.3% | 0.2038 |
| Layer 1+2 (original) | best tag score | 0.25 | 0.604 | 87.3% | 0.3425 |
| Layer 1+2 (original) | under 5% on clean speech | 0.9 | 0.294 | 5.3% | 0.3425 |

## F1 per tag (best-tag-score threshold)

| tag | Layer 1 (original) | Layer 1 (retrained) | Layer 1+2 (original) | n |
|---|---:|---:|---:|---:|
| LAUGH | 0.68 | 0.74 | 0.47 | 105 |
| BREATH | 0.74 | 0.75 | 0.71 | 362 |
| COUGH | 0.51 | 0.31 | 0.09 | 29 |
| DISTRESS_SOUND | 0.50 | 0.67 | 0.35 | 88 |
| EMOTION:NEUTRAL | 0.70 | 0.67 | 0.68 | 552 |
| EMOTION:HAPPY | 0.51 | 0.58 | 0.49 | 230 |
| EMOTION:SAD | 0.62 | 0.63 | 0.54 | 166 |
| EMOTION:ANGRY | 0.75 | 0.76 | 0.68 | 424 |
| EMOTION:ANXIOUS | 0.00 | 0.20 | 0.00 | 15 |
| EMOTION:EXCITED | 0.59 | 0.63 | 0.47 | 201 |
