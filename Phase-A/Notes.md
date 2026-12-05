Step 1 — greedy decode loop: forward pass on full ids each step, argmax of last-position logits, append.
Verified: token-identical to HF generate(do_sample=False) on 20 tokens.
Baseline: 10.1 tok/s on CPU (GPT-2 124M), recomputes full prefix every step.
The generated output is just repeating the same sentence without the main answer and this is because of taking the greedy algorithm while generation of next words just because Greedy commits early. The top first word was " the". Maybe " Paris" was #2. Once " the" is picked, "Paris" no longer fits grammatically, and the sentence heads off another way.


