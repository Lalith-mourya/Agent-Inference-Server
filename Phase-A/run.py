import time, torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
ids = tok("The capital of France is", return_tensors="pt").input_ids   # (1, 5)

def greedy_generate(model, ids, n_new):
    with torch.no_grad():
        for _ in range(n_new):
            logits = (model(ids)).logits
            last_logit = logits[:,-1,:]
            highest_score = last_logit.argmax(dim=-1,keepdim = True)
            ids = torch.cat([ids,highest_score],dim=1)
        
    return ids

t0 = time.perf_counter()
mine = greedy_generate(model, ids, 200)
dt = time.perf_counter() - t0

ref = model.generate(ids, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
print("match:", torch.equal(mine, ref))
print(tok.decode(mine[0]))
print(f"{20/dt:.1f} tokens/sec")