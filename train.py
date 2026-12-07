import torch
import torch.nn as nn
import torch.nn.functional as F
from data import make_batch, EQ
from model import TinyTR

def main():
    torch.manual_seed(0)
    model = TinyTR()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ids,ans = make_batch()
    out = model(ids)


#    position   0  1  2  3  4  5  6  7  8  9
#    row 0      3  +  5  +  2  =  1  0  _  _
#    row 1      3  +  5  +  2  +  4  =  1  4
    # masking everything except the prediced answer
    rows, eq_pos = torch.where(ids == EQ)
    pred_logits= torch.stack([
        out[rows, eq_pos], out[rows, eq_pos + 1]
    ], dim=1)

    
    pred_logits = pred_logits.flatten()
    ans = ans.flatten()   
    loss = F.cross_entropy(pred_logits)

    # TODO: training loop. Sample batches with make_batch(); loss is CE on
    # the two answer positions only (logits at '=' predict tens, logits at
    # tens predict ones). Train a stream model and a no-stream baseline
    # (TinyTR(use_stream=False)) on the same data and steps.
    
    # TODO: ablation harness. Greedy-decode fresh problems and print three
    # accuracies: (a) stream on, (b) stream off (baseline model),
    # (c) stream model with the carried state zeroed at eval — the paper's
    # ablation (GSM8K 21% -> 40%, falls back when zeroed).
    raise NotImplementedError("TODO: ablation harness")


if __name__ == "__main__":
    main()
