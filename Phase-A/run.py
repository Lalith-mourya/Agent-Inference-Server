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


def sample_generate(model,ids,n_new,temperature):
    with torch.no_grad():
        for _ in range(n_new):
            logits = model(ids).logits
            last_logits = logits[:,-1,:]
            scaled  = last_logits/temperature
            prob = torch.softmax(scaled,dim=-1)  # -1  represents the row wise softmax but 0 gives the column wise softmax
            next_id = torch.multinomial(prob,num_samples=1)
            ids = torch.cat([ids,next_id],dim=1)
    return ids

#----------------------------------------------------------------------------------------------------------------------------

t0 = time.perf_counter()
mine = greedy_generate(model, ids, 20)
dt = time.perf_counter() - t0

ref = model.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
print("match:", torch.equal(mine, ref))
print(tok.decode(mine[0])) 
print(f"{20/dt:.1f} tokens/sec")
print("----"*25)
# -------------------------------------------------------------------------------------------------------------------------
# temperature related code for testing the model output
g = greedy_generate(model, ids, 20)
torch.manual_seed(0)
print("1. low T == greedy:", torch.equal(sample_generate(model, ids, 20, 0.001), g))

torch.manual_seed(42); x = sample_generate(model, ids, 20, 1.0)
torch.manual_seed(42); y = sample_generate(model, ids, 20, 1.0)
print("2. same seed, same text:", torch.equal(x, y))

torch.manual_seed(42)
ref = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=1.0,
                     top_k=0, top_p=1.0, pad_token_id=tok.eos_token_id)
print("3. matches HF sampling:", torch.equal(x, ref))

for T in [0.5, 1.0, 1.5]:
    torch.manual_seed(1)
    print(f"\nT={T}:", tok.decode(sample_generate(model, ids, 40, T)[0]))