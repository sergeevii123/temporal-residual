# why make it
I liked this paper because  "model with temporal residual stream writes solutions that are 9–16% shorter" -> concise llms are nice.

# temporal-residual (study base)

Toy-scale scaffold for [The Temporal Residual (arXiv:2611.29843)](https://arxiv.org/pdf/2611.29843):
a second residual stream B, carried token to token; every sublayer reads
u = rA·A + rB·B and writes to both streams (paper eq. 1–2).

![Diagram comparing the standard model with the temporal residual model](cool_slide.png)

Chained addition with disappearing inputs. The prompts `3+5+2=` and
`1+5+2=` end with the same token and require different answers, `10` and `08`.
The exercise is to restrict attention to the current token at every step so
information about earlier operands reaches `=` only through `B`. (this is restriction for toy example, in real scenario model with this state can attend to full sequence but use the state to reason)

## Run

    pip install -r requirements.txt
    python smoke.py        # shapes + data flow, no training

## TODO (yours)

- In `model.py`, restrict attention to the current token in all comparison runs.
- In `model.py`, update `B` from each sublayer output (eq. 1).
- In `train.py`, train with loss on the two answer positions.
- In `train.py`, compare stream on, stream off, and `B` reset between tokens.

CPU-only. Runs on a MacBook Pro.
