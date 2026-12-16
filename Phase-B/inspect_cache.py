# Phase-B/inspect_cache.py
import torch, transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
print("transformers", transformers.__version__)

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
ids = tok("The capital of France is", return_tensors="pt").input_ids

with torch.no_grad():
    out = model(ids, use_cache=True)
cache = out.cache          # if this errors, use: out.past_key_values

# TODO 1: print how many tokens are stored      
print(cache.get_seq_length())
# TODO 2: print how many layers there are      
print(len(cache.layers))
# TODO 3: print layer 0's keys and values shapes 
print(cache.layers[0].keys.shape, cache.layers[0].values.shape)
# TODO 4: add up the numbers in every layer's keys AND values,
#         × 4 bytes, ÷ tokens stored, ÷ 1024 → print KB per token