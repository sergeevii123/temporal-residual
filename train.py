import torch
import torch.nn as nn
import torch.nn.functional as F
from data import make_batch, EQ
from model import TinyTR

def train_step(m, opt, seed):
    ids,ans = make_batch(n=64, seed=seed)
    out = m(ids)

#    position   0  1  2  3  4  5  6  7  8  9
#    row 0      3  +  5  +  2  =  1  0  _  _
#    row 1      3  +  5  +  2  +  4  =  1  4
    # masking everything except the prediced answer
    rows, eq_pos = torch.where(ids == EQ)
    pred_logits= torch.stack([
        out[rows, eq_pos], out[rows, eq_pos + 1]
    ], dim=1)

    
    pred_logits = pred_logits.flatten(0, 1)
    ans = ans.flatten()   
    loss = F.cross_entropy(pred_logits, ans)
    opt.zero_grad()
    loss.backward()
    opt.step()

def train(model, opt, steps):
    for step in range(steps):
        train_step(model, opt, step)
        if step %50 ==0 and model.use_stream: 
            print(model.blocks[0].rB1.item(), model.blocks[0].rB2.item(), model.blocks[1].rB1.item(), model.blocks[1].rB2.item())



def main(use_stream=True, steps=300, restrict_attention_to_last_token=True):
    torch.manual_seed(0)
    model = TinyTR(use_stream=use_stream, restrict_attention_to_last_token=restrict_attention_to_last_token)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    train(model, opt, steps)
    
    model.eval()
    
    ids, ans = make_batch(seed=steps)
    rows, eq_pos = torch.where(ids == EQ)
    with torch.no_grad():
        tens = model(ids)[rows, eq_pos].argmax(-1)
        ids[rows, eq_pos + 1] = tens
        ones = model(ids)[rows, eq_pos + 1].argmax(-1)
    
    accuracy = ((tens == ans[:, 0]) & (ones == ans[:, 1])).float().mean()
    print(f"carry={use_stream}: exact accuracy {accuracy:.1%}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(steps=600)
    main(use_stream=False,steps=600)
    print()
    print("attention not restricted to last token")
    main(restrict_attention_to_last_token=False, steps=600)
    main(use_stream=False,restrict_attention_to_last_token=False, steps=600)
