Step 1 — 
Greedy decode loop: forward pass on full ids each step, argmax of last-position logits, append.
Verified: token-identical to HF generate(do_sample=False) on 20 tokens.
Baseline: 10.1 tok/s on CPU (GPT-2 124M), recomputes full prefix every step.
The generated output is just repeating the same sentence without the main answer and this is because of taking the greedy algorithm while generation of next words just because Greedy commits early. The top first word was " the". Maybe " Paris" was #2. Once " the" is picked, "Paris" no longer fits grammatically, and the sentence heads off another way.


Step 2 — 
Temperature sampling: softmax(logits/T) + multinomial(which is used to select random words along with the highest prob word).
GPT-2 has 50,257 words. Most of them are wrong for any given spot, but none of them gets exactly 0%. An illustrative example: if 50,000 junk words each get 0.0004%, together they add up to 20%. That's a 1-in-5 chance of junk at every step. Over 40 steps, junk is almost guaranteed. Raising T makes the tail fatter, which is why 1.5 fell apart.
High T raises the probability mass which makes the words to get nearly equal prob and generates the output with more noise, and one off-distribution token pushes the context out of distribution and compounds. Truncation (top-k / top-p) bounds the tail mass.T≥1.5 degenerates: tail mass is the problem → top-p next.
Low T loops, makes the model to select only winner all the time and the output may be repeating and mainly equals to the greedy decode(highest prob gets the more priority)

Step 3 — 
Top-p (nucleus) sampling: softmax(logits/T) → sort desc → cumsum → drop tokens whose earlier mass already > p → scatter mask back to vocab order → masked_fill 0 → multinomial.
Verified: p=1 == plain sampling, tiny p == greedy, bit-exact vs HF generate(do_sample=True, top_k=0, top_p=0.9).
Cuts the long tail before sampling: variety without the junk. Checking the *earlier* mass (cum - prob) always keeps the top token, so the nucleus is never empty.
