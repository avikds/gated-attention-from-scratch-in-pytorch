# Gated Attention from Scratch in PyTorch

Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (Qiu et al., 2025), rebuilt in PyTorch at CPU size on TinyStories. Build standard multi-head attention in the paper's notation and show that each head applies one low-rank linear map, W_V W_O, to every token. Build the paper's gate, Y' = Y * sigmoid(X W_theta), with every switch the paper compares: the five positions G1 to G5, elementwise or headwise scores, head-specific or head-shared, multiplicative or additive, sigmoid, SiLU or the non-sparse sigmoid, input-dependent or not. Put the gate at the position the paper recommends, the output of scaled dot-product attention, inside a small pre-norm GPT whose feed-forward width shrinks to keep the parameter count equal. Write the paper's measurements: the share of attention on the first token (the attention sink), the largest hidden activation, the mean gating score and the sparsity it causes. The final script trains the baseline and the gated model at two maximum learning rates, trains one model per gate variant, and prints losses, attention shares and gating scores next to the paper's numbers, with a plain note on what a model this small does and does not reproduce.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** RMSNorm
- [x] **2.** sdpa
- [x] **3.** Attention
- [x] **4.** merged_head_map
- [x] **5.** gate_activation
- [x] **6.** Gate
- [x] **7.** GatedAttention
- [x] **8.** Block
- [x] **9.** GatedGPT
- [x] **10.** first_token_share
- [x] **11.** max_activation
- [x] **12.** gate_stats
- [x] **13.** lr_at
- [x] **14.** train

---

Built on Deep-ML.
