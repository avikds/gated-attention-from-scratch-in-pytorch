"""
Gated Attention from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Gated Attention from scratch (Qiu et al., 2025, "Gated Attention for Large Language Models: Non-linearity,
Sparsity, and Attention-Sink-Free"), at CPU size on TinyStories.

Story: load TinyStories as rows that all begin with the same start token; build a small pre-norm GPT with standard
attention and the same GPT with the paper's gate on the SDPA output (G1), the feed-forward width reduced so both have
the same number of parameters; check the low-rank value-output map; train baseline and gated at two maximum learning
rates and print the losses side by side; then train one model per gate variant and print the paper's three
measurements (mean gating score, largest hidden activation, share of attention on the first token) next to the
paper's numbers. The paper trains 1.7B and 15B parameter models on up to 3.5T tokens; ours is a few minutes on one
CPU, so its numbers are printed for direction, not size, and the closing note says what did not carry over.
"""
import re
import math
import time
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


WORD_PATTERN = re.compile(r"[a-z]+|[0-9]|[^\sa-z0-9]")


def load_corpus(n_ctx=48, vocab_size=512, n_valid=1000):
    """TinyStories as rows of token ids: returns (train, valid, vocab).

    Each story is lower-cased and cut into words, digits and single punctuation marks. vocab is the list
    ["<bos>", "<unk>"] followed by the vocab_size - 2 most frequent tokens of the kept text (ties by spelling);
    every other token becomes "<unk>" (id 1). A row is "<bos>" (id 0) followed by the first n_ctx - 1 tokens of one
    story; shorter stories are dropped. So the first token of every row is the same start token: the position whose
    share of attention the paper tracks. The last n_valid rows are the validation set. train and valid are int64
    tensors of shape (rows, n_ctx)."""
    import dml_data
    rows = []
    for story in dml_data.load("tinystories").stories:
        words = WORD_PATTERN.findall(story[:12 * n_ctx].lower())
        if len(words) >= n_ctx - 1:
            rows.append(words[:n_ctx - 1])
    counts = collections.Counter(w for r in rows for w in r)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = ["<bos>", "<unk>"] + [w for w, _ in ranked[:vocab_size - 2]]
    ids = {w: i for i, w in enumerate(vocab)}
    data = torch.tensor([[0] + [ids.get(w, 1) for w in r] for r in rows])
    return data[:-n_valid], data[-n_valid:], vocab


def get_batch(data, batch_size, generator=None):
    """batch_size random rows (with replacement) of data, an int64 tensor of shape (rows, n_ctx)."""
    return data[torch.randint(0, len(data), (batch_size,), generator=generator)]

# Make get_batch accessible to the train() function in model.py
import model
model.get_batch = get_batch

N_CTX, VOCAB, D_MODEL, N_LAYERS, H, D_FF = 48, 512, 64, 3, 4, 256
BATCH, STEPS, WARMUP = 24, 160, 16
LR_LOW, LR_HIGH = 1e-2, 5e-2

# The paper's analysis table for its 15B mixture-of-experts models: mean gating score, mean over layers of the
# largest hidden activation (M-Act), share of attention on the first token (F-Attn), average perplexity.
PAPER = {
    "baseline": (None, 1053, 0.467, 6.026),
    "G1 elementwise": (0.116, 94, 0.048, 5.761),
    "G1 headwise": (0.172, 98, 0.073, 5.792),
    "G1 head-shared": (0.271, 286, 0.301, 5.801),
    "G2 (values) elementwise": (0.221, 125, 0.297, 5.820),
    "G1 input-independent": (0.335, 471, 0.364, 5.917),
    "G1 NS-sigmoid": (0.653, 892, 0.451, 5.900),
}
VARIANTS = [
    ("baseline", dict()),
    ("G1 elementwise", dict(position="G1")),
    ("G1 headwise", dict(position="G1", granularity="headwise")),
    ("G1 head-shared", dict(position="G1", shared=True)),
    ("G2 (values) elementwise", dict(position="G2")),
    ("G1 input-independent", dict(position="G1", input_dependent=False)),
    ("G1 NS-sigmoid", dict(position="G1", act="ns_sigmoid")),
]


def smooth(losses, coeff=0.9):
    """Exponential moving average of a loss curve, the smoothing the paper applies to its training curves."""
    out, avg = [], losses[0]
    for v in losses:
        avg = coeff * avg + (1 - coeff) * v
        out.append(avg)
    return out


@torch.no_grad()
def measure(model, valid, n_rows=256):
    """Held-out loss and the paper's three measurements on the first n_rows validation rows."""
    model.eval()
    idx = valid[:n_rows]
    logits = model(idx[:, :-1])
    out = {"loss": float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), idx[:, 1:].reshape(-1)))}
    out["f_attn_layers"] = [first_token_share(b.attn.last_S) for b in model.blocks]
    out["f_attn"] = float(np.mean(out["f_attn_layers"]))
    out["m_act_layers"], out["m_act"] = max_activation(model.last_hidden)
    out["gate"] = None
    if model.blocks[0].attn.gate is not None:
        out["gate"] = [gate_stats(b.attn.last_Y, b.attn.gate.last_score) for b in model.blocks]
    return out


def run(valid, train_data, max_lr, **kw):
    """Train one model from the same seed and batches; returns (model, losses, measurements, seconds)."""
    torch.manual_seed(0)
    model = GatedGPT(VOCAB, N_CTX, D_MODEL, N_LAYERS, H, D_FF, **kw)
    t = time.time()
    losses = train(model, train_data, STEPS, BATCH, max_lr, WARMUP, max_lr / 50, torch.Generator().manual_seed(0))
    seconds = time.time() - t
    diverged = len(losses) < STEPS
    return model, losses, (None if diverged else measure(model, valid)), seconds


def loss_row(label, losses, m):
    if m is None:
        return f"      {label:16s} diverged at update {len(losses)} (the paper prints '-' for such a run)"
    return (f"      {label:16s} {smooth(losses)[-1]:14.3f} {max(losses[STEPS // 2:]):18.3f} {m['loss']:10.3f} {math.exp(m['loss']):11.1f}")


def main():
    t0 = time.time()
    torch.set_num_threads(1)  # one core, like the grader; also makes runs repeatable
    train_data, valid, vocab = load_corpus(N_CTX, VOCAB)
    n = N_CTX - 1
    uniform = sum(1.0 / (i + 1) for i in range(n)) / n
    print(f"[1] TinyStories: {len(train_data):,} training rows and {len(valid):,} validation rows of {N_CTX} tokens, each")
    print(f"    starting with the same start token. Word-level vocabulary of {len(vocab)} tokens;"
          f" {100 * float((train_data == 1).float().mean()):.1f}% of tokens are <unk>.")
    print("    (paper: 3.5 trillion tokens, context 4,096.)")

    # ---- 2. the models ----
    count = lambda m: sum(p.numel() for p in m.parameters())
    print(f"\n[2] GatedGPT: {N_LAYERS} pre-norm blocks, d_model = {D_MODEL}, h = {H} heads (d_k = {D_MODEL // H}), FFN width {D_FF},"
          f" learned positions.")
    print("    (paper: 1.7B-parameter dense models of 28 and 48 layers and 15B mixture-of-experts models.)")
    print("    With a gate the FFN gives up units so the parameter count does not exceed the baseline's:")
    print(f"      {'variant':26s} {'gate weights/layer':>18s} {'FFN width':>10s} {'parameters':>11s}")
    for label, kw in VARIANTS:
        m = GatedGPT(VOCAB, N_CTX, D_MODEL, N_LAYERS, H, D_FF, **kw)
        g = m.blocks[0].attn.gate
        print(f"      {label:26s} {0 if g is None else count(g):18,d} {m.blocks[0].fc1.out_features:10d} {count(m):11,d}")
    print("    (paper, added parameters in millions: G1 elementwise 201, G1 headwise 1.6, G2 elementwise 25.)")
    torch.manual_seed(0)
    probe = GatedGPT(VOCAB, N_CTX, D_MODEL, N_LAYERS, H, D_FF).double()
    ranks = [int(torch.linalg.matrix_rank(merged_head_map(probe.blocks[0].attn, k))) for k in range(H)]
    print(f"    Low-rank check, block 1 of the baseline: the merged maps W_V^k W_O^k are {D_MODEL} x {D_MODEL} with ranks {ranks}"
          f" (d_k = {D_MODEL // H}).")

    # ---- 3. two maximum learning rates ----
    print(f"\n[3] Baseline against the G1 gate at two maximum learning rates. {STEPS} AdamW updates of {BATCH} rows, warm-up"
          f" {WARMUP},")
    print("    cosine decay to max/50, same seed and batches for every run, no gradient clipping.")
    print(f"    (paper: 4e-3 against 8e-3 on 48-layer dense models; ours differ by a factor of {LR_HIGH / LR_LOW:.0f}, not 2.)")
    results, total_train = {}, 0.0
    for lr in (LR_LOW, LR_HIGH):
        print(f"    max lr {lr:g}:")
        print(f"      {'':16s} {'smoothed train':>14s} {'max in second half':>18s} {'held-out':>10s} {'perplexity':>11s}")
        for label, kw in VARIANTS[:2]:
            model, losses, m, sec = run(valid, train_data, lr, **kw)
            results[label, lr] = (model, losses, m)
            total_train += sec
            print(loss_row(label, losses, m))
    print("    smoothed train: last value of the training loss smoothed with coefficient 0.9, as the paper smooths its")
    print("    curves. max in second half: the largest single training loss in the second half of the run.")
    held = {k: (v[2]["loss"] if v[2] else float("inf")) for k, v in results.items()}
    gap_low = held["baseline", LR_LOW] - held["G1 elementwise", LR_LOW]
    gap_high = held["baseline", LR_HIGH] - held["G1 elementwise", LR_HIGH]
    cost_base = held["baseline", LR_HIGH] - held["baseline", LR_LOW]
    cost_gate = held["G1 elementwise", LR_HIGH] - held["G1 elementwise", LR_LOW]
    finite = all(math.isfinite(v) for v in held.values())
    if finite:
        print(f"    ours: the gate changes the held-out loss by {-gap_low:+.3f} at the low rate and {-gap_high:+.3f} at the high rate;")
        print(f"    raising the rate costs the baseline {cost_base:+.3f} and the gated model {cost_gate:+.3f}.")
    print("    paper (48 layers, average perplexity): baseline 7.421 at 4e-3 and 9.195 at 8e-3; gated 7.288 and 7.325;")
    print("    in a second configuration the baseline diverges at 8e-3 and the gated model reaches 7.078.")

    # ---- 4. the variants ----
    print(f"\n[4] One model per gate variant at max lr {LR_LOW:g}, measured on {min(256, len(valid))} validation rows. Gate score: mean over")
    print("    layers of the mean gating score. M-Act: mean over layers of the largest absolute hidden value. F-Attn:")
    print(f"    mean over layers, heads and all query positions of the attention on token 0 (uniform attention: {uniform:.3f}).")
    print(f"      {'variant':26s} {'gate score':>10s} {'below 0.5':>10s} {'M-Act':>8s} {'F-Attn':>7s} {'held-out':>9s}   |"
          f" {'paper: score':>12s} {'M-Act':>6s} {'F-Attn':>7s} {'PPL':>6s}")
    table = {}
    for label, kw in VARIANTS:
        if (label, LR_LOW) in results:
            model, losses, m = results[label, LR_LOW]
        else:
            model, losses, m, sec = run(valid, train_data, LR_LOW, **kw)
            total_train += sec
        table[label] = m
        p = PAPER[label]
        ps = "-" if p[0] is None else f"{p[0]:.3f}"
        if m is None:
            print(f"      {label:26s} diverged at update {len(losses)}".ljust(84) + f"| {ps:>12s} {p[1]:6d} {p[2]:7.3f} {p[3]:6.3f}")
            continue
        if m["gate"] is None:
            score, half = "-", "-"
        else:
            score = f"{np.mean([s['mean_score'] for s in m['gate']]):.3f}"
            half = f"{np.mean([s['below_half'] for s in m['gate']]):.3f}"
        print(f"      {label:26s} {score:>10s} {half:>10s} {m['m_act']:8.1f} {m['f_attn']:7.3f} {m['loss']:9.3f}   |"
              f" {ps:>12s} {p[1]:6d} {p[2]:7.3f} {p[3]:6.3f}")
    base, gated = table["baseline"], table["G1 elementwise"]
    if base is not None:
        print("    F-Attn per layer, baseline:       " + "  ".join(f"{v:.3f}" for v in base["f_attn_layers"]))
    if gated is not None:
        print("    F-Attn per layer, G1 elementwise: " + "  ".join(f"{v:.3f}" for v in gated["f_attn_layers"]))

    # ---- 5. sparsity of the SDPA output ----
    if gated is not None:
        print("\n[5] G1 elementwise: share of SDPA output entries with absolute value below 0.01, per layer.")
        print(f"      {'layer':>5s} {'mean score':>11s} {'before gate':>12s} {'after gate':>11s} {'before x mean score':>20s}")
        for i, s in enumerate(gated["gate"]):
            print(f"      {i + 1:5d} {s['mean_score']:11.3f} {s['sparsity_before']:12.3f} {s['sparsity_after']:11.3f}"
                  f" {s['sparsity_mean_scaled']:20.3f}")
        more = all(s["sparsity_after"] > s["sparsity_mean_scaled"] for s in gated["gate"])
        print("    paper (appendix): the gate raises this share more than multiplying by the average score does."
              f" Ours: {'the same in every layer' if more else 'not in every layer'}.")

    # ---- 6. what carried over ----
    print("\n[6] What this small run does and does not reproduce:")
    ok = [k for k in table if table[k] is not None]
    score = {k: float(np.mean([s["mean_score"] for s in table[k]["gate"]])) for k in ok if table[k]["gate"] is not None}
    loss = {k: table[k]["loss"] for k in ok}
    yn = lambda cond: "reproduced" if cond else "NOT reproduced"
    if "baseline" in loss and "G1 elementwise" in loss:
        print(f"    - The G1 gate lowers the loss at equal parameters: {yn(loss['G1 elementwise'] < loss['baseline'])}"
              f" ({loss['baseline']:.3f} to {loss['G1 elementwise']:.3f}).")
    if finite:
        print(f"    - The gated model loses less than the baseline when the learning rate is raised: {yn(cost_gate < cost_base)}.")
    else:
        print("    - Raising the learning rate: at least one run diverged, see the table in [3].")
    if "baseline" in loss:
        sink = base["f_attn"] > 2 * uniform
        print(f"    - Attention sink: the baseline's F-Attn is {base['f_attn']:.3f} against {uniform:.3f} for uniform attention. Counting")
        print("      a sink as more than twice the uniform value, " + ("a sink formed." if sink else "NO sink formed in a model this small and this"))
        if not sink:
            print("      briefly trained. The paper's main attention result (0.467 falling to 0.048) has nothing to act on")
            print("      here; the F-Attn column shows the measurement, not the effect.")
    if all(k in score for k in ("G1 elementwise", "G1 NS-sigmoid", "G1 input-independent", "G2 (values) elementwise")):
        order = score["G1 elementwise"] < min(score["G2 (values) elementwise"], score["G1 input-independent"], score["G1 NS-sigmoid"])
        print(f"    - G1 scores are lower than the value-gate, input-independent and NS-sigmoid scores: {yn(order)}.")
    if "G1 head-shared" in score and "G1 elementwise" in score:
        print(f"    - Head-shared scores are higher than head-specific ones (paper 0.271 against 0.116): "
              f"{yn(score['G1 head-shared'] > score['G1 elementwise'])} ({score['G1 head-shared']:.3f} against {score['G1 elementwise']:.3f}).")
    gates = [k for k in loss if k != "baseline"]
    if gates:
        best = min(gates, key=lambda k: loss[k])
        print(f"    - The paper's ranking has G1 elementwise first. Ours: {best} has the lowest held-out loss"
              + (", as in the paper." if best == "G1 elementwise" else ";"))
        if best != "G1 elementwise":
            print(f"      after {STEPS} updates the ranking of gate variants reflects how fast each one trains, not the paper's result.")
    if "baseline" in loss and "G1 elementwise" in loss:
        print(f"    - M-Act: {base['m_act']:.1f} for the baseline and {gated['m_act']:.1f} with the gate. The paper's massive activations"
              " (1053 against 94)")
        print("      build up over many layers and trillions of tokens; values this small are not that phenomenon.")
    print("    Not attempted: the context-length extension results (they need rotary embeddings and long sequences) and")
    print("    the benchmark scores. One seed per run, so small differences between rows are within noise.")
    print(f"\n[done in {time.time() - t0:.0f}s, of which {total_train:.0f}s training]")


if __name__ == "__main__":
    main()

