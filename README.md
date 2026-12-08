# why make it
I liked this paper because  "model with temporal residual stream writes solutions that are 9–16% shorter" -> concise llms are nice.

# temporal-residual (study base)

Toy-scale scaffold for [The Temporal Residual (arXiv:2611.29843)](https://arxiv.org/pdf/2611.29843):
a second residual stream B, carried token to token; every sublayer reads
u = rA·A + rB·B and writes to both streams (paper eq. 1–2).

![Diagram comparing the standard model with the temporal residual model](cool_slide.png)

Chained addition with disappearing inputs. The prompts `3+5+2=` and
`1+5+2=` end with the same token and require different answers, `10` and `08`.
First exercise is to restrict attention to the current token at every step so
information about earlier operands reaches `=` only through `B`. (this is restriction for toy example, in real scenario model with this state can attend to full sequence but use the state to reason).
Then try normal attention and compare with/without carry

## Run

    pip install -r requirements.txt
    python smoke.py        # shapes + data flow, no training
    python train.py - trains with carry and without out

## results
for 600 steps with restricting attention to just last token 
```
python train.py 
carry=True: exact accuracy 78.9%
carry=False: exact accuracy 8.6%
```

for 600 steps with full normal attention (not restricted to last token)
```
python train.py 
carry=True: exact accuracy 86.7%
carry=False: exact accuracy 80.5%
```
carry accuracy impoves with full attention which is expected, with carry is still better