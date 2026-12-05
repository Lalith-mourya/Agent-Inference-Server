import torch
from transformers import GPT2LMHeadModel

sd = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()   # the real weights
ref = torch.load("ref_outputs.pt")                          # the answer key
wte = sd["transformer.wte.weight"]    # (50257, 768)
wpe = sd["transformer.wpe.weight"]    # (1024, 768)

def embed(ids):
    B, T = ids.shape
    tok = wte[ids]
    positions = torch.arange(T)
    pos = wpe[positions]
    return tok + pos
    # ids:    (B, T) token IDs
    # return: (B, T, 768)
    ...   # YOUR CODE: 2–4 lines

x = embed(ref["ids"])
expected = ref["hidden"][0]           # HF's output before block 1
print("shapes:", x.shape, expected.shape)
print("max diff:", (x - expected).abs().max().item())
print("match:", torch.allclose(x, expected, atol=1e-5))