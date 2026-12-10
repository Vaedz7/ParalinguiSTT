# Hallucination Rate — Tag-Free Control Set

Control set size: 300 utterances (clean speech, no non-verbal events, neutral tone).
Any tag emitted at all is a false positive by construction. Required: below 5%.

| pipeline | hallucination rate | verdict |
|---|---:|---|
| Layer 1 best-F1 t=0.3 | 100.00% | FAIL |
| Layer 1+2 best-F1 t=0.25 | 100.00% | FAIL |
| Layer 1+2 low-halluc t=0.95 | 3.33% | PASS |

## Per-category breakdown

### Layer 1 best-F1 t=0.3

| category | false positives |
|---|---:|
| EMOTION:NEUTRAL | 264 |
| BREATH | 95 |
| EMOTION:ANGRY | 17 |
| EMOTION:SAD | 15 |
| EMOTION:EXCITED | 3 |
| EMOTION:HAPPY | 1 |

### Layer 1+2 best-F1 t=0.25

| category | false positives |
|---|---:|
| EMOTION:NEUTRAL | 227 |
| BREATH | 217 |
| EMOTION:ANGRY | 73 |
| LAUGH | 22 |
| DISTRESS_SOUND | 19 |

### Layer 1+2 low-halluc t=0.95

| category | false positives |
|---|---:|
| EMOTION:NEUTRAL | 7 |
| BREATH | 3 |
