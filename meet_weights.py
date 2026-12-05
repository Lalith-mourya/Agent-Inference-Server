import torch, tiktoken
from transformers import GPT2LMHeadModel

ref = GPT2LMHeadModel.from_pretrained("gpt2").eval()     # downloads official GPT-2 (~500 MB)
for name, w in ref.state_dict().items():                  # every weight, by name
    if ".h." in name and not name.startswith("transformer.h.0."):
        continue                                          # 12 blocks look alike; show block 0 only
    print(f"{name:45s} {tuple(w.shape)}")

enc = tiktoken.get_encoding("gpt2")
ids = torch.tensor([enc.encode("The capital of France is")])
with torch.no_grad():
    out = ref(ids, output_hidden_states=True)             # also keep every layer's output
print("ids:", ids, ids.shape)
print("logits:", out.logits.shape)
torch.save({"ids": ids, "logits": out.logits, "hidden": out.hidden_states}, "ref_outputs.pt")

