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


def top_p_generate(model,ids,n_new,temperature,top_p):
    with torch.no_grad():
        for _ in range(n_new):
            logits = model(ids).logits
            last_logits = logits[:,-1,:]
            scaled = last_logits/temperature
            prob = torch.softmax(scaled,dim=-1)
            sorted_probs, sorted_idx = torch.sort(prob,descending=True,dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)                       # ★ running total
            remove_sorted = (cum - sorted_probs) > top_p                   # ★ earlier words already > p?
            remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)  # back to real IDs
            prob = prob.masked_fill(remove, 0.0)                           #   zero the cut words
            next_id = torch.multinomial(prob, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
    return ids



#----------------------------------------------------------------------------------------------------------------------------
print("Test for greedy_generate")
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
print("Test for sample_generate \n")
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
print("----"*25)
#-------------------------------------------------------------------------------------------------------------------------------
# TOP-P related code for testing the model output
print("Test for Top_p_generate \n")

torch.manual_seed(7); a = top_p_generate(model, ids, 20, 1.0, 1.0)
torch.manual_seed(7); b = sample_generate(model, ids, 20, 1.0)
print("1. p=1 == plain sampling:", torch.equal(a, b))

print("2. tiny p == greedy:", torch.equal(top_p_generate(model, ids, 20, 1.0, 1e-6),
                                          greedy_generate(model, ids, 20)))

torch.manual_seed(42); x = top_p_generate(model, ids, 20, 1.0, 0.9)
torch.manual_seed(42)
ref = model.generate(ids, max_new_tokens=20, do_sample=True, temperature=1.0,
                     top_k=0, top_p=0.9, pad_token_id=tok.eos_token_id)
print("3. matches HF top-p:", torch.equal(x, ref))

for T in [1.0, 1.5]:
    torch.manual_seed(1)
    print(f"\nT={T}, p=0.9:", tok.decode(top_p_generate(model, ids, 40, T, 0.9)[0]))

print("----"*25)
#-------------------------------------------------------------------------------------------------------------------------------
