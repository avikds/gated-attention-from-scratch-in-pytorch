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

## Results

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
[1] TinyStories: 2,118,452 training rows and 1,000 validation rows of 48 tokens, each
    starting with the same start token. Word-level vocabulary of 512 tokens; 10.1% of tokens are <unk>.
    (paper: 3.5 trillion tokens, context 4,096.)

[2] GatedGPT: 3 pre-norm blocks, d_model = 64, h = 4 heads (d_k = 16), FFN width 256, learned positions.
    (paper: 1.7B-parameter dense models of 28 and 48 layers and 15B mixture-of-experts models.)
    With a gate the FFN gives up units so the parameter count does not exceed the baseline's:
      variant                    gate weights/layer  FFN width  parameters
      baseline                                    0        256     216,512
      G1 elementwise                          4,096        224     216,512
      G1 headwise                               256        254     216,512
      G1 head-shared                          4,096        224     216,512
      G2 (values) elementwise                 4,096        224     216,512
      G1 input-independent                       64        255     216,320
      G1 NS-sigmoid                           4,096        224     216,512
    (paper, added parameters in millions: G1 elementwise 201, G1 headwise 1.6, G2 elementwise 25.)
    Low-rank check, block 1 of the baseline: the merged maps W_V^k W_O^k are 64 x 64 with ranks [16, 16, 16, 16] (d_k = 16).

[3] Baseline against the G1 gate at two maximum learning rates. 160 AdamW updates of 24 rows, warm-up 16,
    cosine decay to max/50, same seed and batches for every run, no gradient clipping.
    (paper: 4e-3 against 8e-3 on 48-layer dense models; ours differ by a factor of 5, not 2.)
    max lr 0.01:
                       smoothed train max in second half   held-out  perplexity
C:\Users\avikd\AppData\Roaming\Python\Python314\site-packages\triton\windows_utils.py:465: UserWarning: Failed to find CUDA. Install CUDA Toolkit (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME / CUDA_PATH environment variable.
  warnings.warn("Failed to find CUDA."
      baseline                  3.223              3.903      3.253        25.9
      G1 elementwise            2.559              2.906      2.527        12.5
    max lr 0.05:
                       smoothed train max in second half   held-out  perplexity
      baseline                  3.479              3.892      3.545        34.6
      G1 elementwise            3.041              3.496      3.053        21.2
    smoothed train: last value of the training loss smoothed with coefficient 0.9, as the paper smooths its
    curves. max in second half: the largest single training loss in the second half of the run.
    ours: the gate changes the held-out loss by -0.726 at the low rate and -0.491 at the high rate;
    raising the rate costs the baseline +0.292 and the gated model +0.526.
    paper (48 layers, average perplexity): baseline 7.421 at 4e-3 and 9.195 at 8e-3; gated 7.288 and 7.325;
    in a second configuration the baseline diverges at 8e-3 and the gated model reaches 7.078.

[4] One model per gate variant at max lr 0.01, measured on 256 validation rows. Gate score: mean over
    layers of the mean gating score. M-Act: mean over layers of the largest absolute hidden value. F-Attn:
    mean over layers, heads and all query positions of the attention on token 0 (uniform attention: 0.094).
      variant                    gate score  below 0.5    M-Act  F-Attn  held-out   | paper: score  M-Act  F-Attn    PPL
      baseline                            -          -     20.3   0.053     3.253   |            -   1053   0.467  6.026
      G1 elementwise                  0.377      0.714     17.2   0.101     2.527   |        0.116     94   0.048  5.761
      G1 headwise                     0.214      0.899     20.8   0.077     2.707   |        0.172     98   0.073  5.792
      G1 head-shared                  0.285      0.837     17.9   0.103     2.573   |        0.271    286   0.301  5.801
      G2 (values) elementwise         0.404      0.694     14.1   0.079     2.545   |        0.221    125   0.297  5.820
      G1 input-independent            0.482      0.875     18.8   0.102     2.512   |        0.335    471   0.364  5.917
      G1 NS-sigmoid                   0.655      0.000     13.5   0.104     2.574   |        0.653    892   0.451  5.900
    F-Attn per layer, baseline:       0.060  0.040  0.060
    F-Attn per layer, G1 elementwise: 0.097  0.102  0.103

[5] G1 elementwise: share of SDPA output entries with absolute value below 0.01, per layer.
      layer  mean score  before gate  after gate  before x mean score
          1       0.492        0.072       0.197                0.145
          2       0.352        0.017       0.091                0.051
          3       0.286        0.016       0.087                0.055
    paper (appendix): the gate raises this share more than multiplying by the average score does. Ours: the same in every layer.

[6] What this small run does and does not reproduce:
    - The G1 gate lowers the loss at equal parameters: reproduced (3.253 to 2.527).
    - The gated model loses less than the baseline when the learning rate is raised: NOT reproduced.
    - Attention sink: the baseline's F-Attn is 0.053 against 0.094 for uniform attention. Counting
      a sink as more than twice the uniform value, NO sink formed in a model this small and this
      briefly trained. The paper's main attention result (0.467 falling to 0.048) has nothing to act on
      here; the F-Attn column shows the measurement, not the effect.
    - G1 scores are lower than the value-gate, input-independent and NS-sigmoid scores: reproduced.
    - Head-shared scores are higher than head-specific ones (paper 0.271 against 0.116): NOT reproduced (0.285 against 0.377).
    - The paper's ranking has G1 elementwise first. Ours: G1 input-independent has the lowest held-out loss;
      after 160 updates the ranking of gate variants reflects how fast each one trains, not the paper's result.
    - M-Act: 20.3 for the baseline and 17.2 with the gate. The paper's massive activations (1053 against 94)
      build up over many layers and trillions of tokens; values this small are not that phenomenon.
    Not attempted: the context-length extension results (they need rotary embeddings and long sequences) and
    the benchmark scores. One seed per run, so small differences between rows are within noise.

[done in 230s, of which 89s training]
```
