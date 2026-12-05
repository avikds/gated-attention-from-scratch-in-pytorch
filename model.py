"""
Gated Attention from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - RMSNorm
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """Apply RMS normalization over the last dimension without mean subtraction or bias."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Calculate the root mean square over the last dimension.
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)

        # Normalize the input and apply the learnable scaling parameter.
        return (x / rms) * self.weight

# Step 2 - sdpa
import math


def sdpa(Q, K, V):
    """
    Compute causal scaled dot-product attention.

    Args:
        Q: Query tensor of shape (..., n, d_k).
        K: Key tensor of shape (..., n, d_k).
        V: Value tensor of shape (..., n, d_k).

    Returns:
        Y: Attention output of shape (..., n, d_k).
        S: Attention scores of shape (..., n, n).
    """

    # Number of tokens and the attention head dimension.
    n = Q.size(-2)
    d_k = Q.size(-1)

    # Compute scaled dot-product attention scores.
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Create a causal mask: True for positions that must be masked.
    causal_mask = torch.triu(
        torch.ones(n, n, dtype=torch.bool, device=Q.device),
        diagonal=1
    )

    # Prevent each token from attending to future tokens.
    scores = scores.masked_fill(causal_mask, float("-inf"))

    # Apply softmax over the last dimension to obtain attention weights.
    S = torch.softmax(scores, dim=-1)

    # Compute the weighted sum of value vectors.
    Y = torch.matmul(S, V)

    return Y, S

# Step 3 - Attention
class Attention(nn.Module):
    """
    Standard multi-head attention.

    Q, K, V = XW_Q, XW_K, XW_V
    O = Concat(head_1, ..., head_h)W_O
    """

    def __init__(self, d_model, h):
        super().__init__()

        # Number of attention heads and dimension of each head.
        self.h = h
        self.d_k = d_model // h

        # Linear projections for queries, keys, values, and output.
        # Bias is disabled for all four projections.
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        # Stores the attention scores from the most recent forward pass.
        self.last_S = None

    def split(self, t):
        """
        Split the projected tensor into multiple attention heads.

        Args:
            t: Tensor of shape (B, n, h * d_k).

        Returns:
            Tensor of shape (B, h, n, d_k).
        """
        B, n, _ = t.shape

        # Separate the head dimension and move it before the sequence dimension.
        return t.reshape(B, n, self.h, self.d_k).transpose(1, 2)

    def merge(self, t):
        """
        Merge multiple attention heads into a single representation.

        Args:
            t: Tensor of shape (B, h, n, d_k).

        Returns:
            Tensor of shape (B, n, h * d_k).
        """
        B, h, n, d_k = t.shape

        # Move the head dimension after the sequence dimension and concatenate.
        return t.transpose(1, 2).contiguous().reshape(
            B, n, h * d_k
        )

    def forward(self, X):
        """
        Apply causal multi-head attention.

        Args:
            X: Input tensor of shape (B, n, d_model).

        Returns:
            O: Output tensor of shape (B, n, d_model).

        Also stores the detached attention scores in self.last_S
        with shape (B, h, n, n).
        """

        # Project the input into queries, keys, and values.
        Q = self.split(self.W_Q(X))
        K = self.split(self.W_K(X))
        V = self.split(self.W_V(X))

        # Compute scaled dot-product attention across all heads.
        Y, S = sdpa(Q, K, V)

        # Store attention scores without retaining the computation graph.
        self.last_S = S.detach()

        # Merge all attention heads into the original model dimension.
        Y = self.merge(Y)

        # Apply the final output projection.
        O = self.W_O(Y)

        return O

# Step 4 - merged_head_map
def merged_head_map(attn, k):
    """
    Return the combined value-output projection matrix for head k.

    Uses the row-vector convention:
        X @ W_V_head @ W_O_head

    Args:
        attn: An initialized Attention layer.
        k: Zero-indexed attention head.

    Returns:
        Tensor of shape (d_model, d_model), representing
        W_V^(k) @ W_O^(k).
    """

    # Dimension of each attention head.
    d_k = attn.d_k

    # Identify the columns belonging to head k.
    start = k * d_k
    end = (k + 1) * d_k

    # Extract the value projection matrix for head k.
    W_V_head = attn.W_V.weight.T[:, start:end]

    # Extract the corresponding rows of the output projection.
    W_O_head = attn.W_O.weight.T[start:end, :]

    # Combine both projections into a single linear map.
    return W_V_head @ W_O_head

# Step 5 - gate_activation
def gate_activation(z, act="sigmoid"):
    """
    Apply the selected activation function to gate pre-activations.

    Args:
        z: Input tensor of any shape.
        act: Activation function. Supported options:
            - "sigmoid": Standard sigmoid activation.
            - "ns_sigmoid": Non-sparse sigmoid activation.
            - "silu": Sigmoid Linear Unit activation.
            - "identity": Returns the input unchanged.

    Returns:
        Tensor of the same shape as z containing gating scores.

    Raises:
        ValueError: If an unsupported activation name is provided.
    """

    if act == "sigmoid":
        # Standard sigmoid: scores lie in the range (0, 1).
        return torch.sigmoid(z)

    elif act == "ns_sigmoid":
        # Non-sparse sigmoid: shifts scores into the range (0.5, 1).
        return 0.5 + 0.5 * torch.sigmoid(z)

    elif act == "silu":
        # SiLU (Swish): z multiplied by its sigmoid.
        return z * torch.sigmoid(z)

    elif act == "identity":
        # Identity activation: returns the pre-activations unchanged.
        return z

    else:
        raise ValueError(
            f"Unsupported activation '{act}'. "
            "Choose from 'sigmoid', 'ns_sigmoid', 'silu', or 'identity'."
        )

# Step 6 - Gate
class Gate(nn.Module):
    """
    Gated attention mechanism.

    Applies either:
        Y' = Y * gate_activation(X @ W_theta)
    or:
        Y' = Y + gate_activation(X @ W_theta)

    Supports elementwise and headwise gating, shared and
    head-specific scores, and input-dependent or fixed gates.
    """

    def __init__(
        self,
        d_model,
        h,
        d_k,
        granularity="elementwise",
        shared=False,
        additive=False,
        act="sigmoid",
        input_dependent=True
    ):
        super().__init__()

        # Store gate configuration.
        self.h = h
        self.shared = shared
        self.additive = additive
        self.act = act
        self.input_dependent = input_dependent

        # Determine the number of gating scores required.
        if granularity == "elementwise":
            m = h * d_k
        elif granularity == "headwise":
            m = h
        else:
            raise ValueError(
                "Invalid granularity. Choose 'elementwise' or 'headwise'."
            )

        self.granularity = granularity

        # Create either a learnable input projection or a fixed gate.
        if input_dependent:
            self.W_theta = nn.Linear(d_model, m, bias=False)
        else:
            # Zero initialization gives a sigmoid score of 0.5.
            self.theta = nn.Parameter(torch.zeros(m))

        # Stores gating scores from the most recent forward pass.
        self.last_score = None

    def score(self, X):
        """
        Compute gating scores from the input tensor.

        Args:
            X: Input tensor of shape (B, n, d_model).

        Returns:
            Gating scores with shape:
                (B, h, n, d_k) for elementwise gating.
                (B, h, n, 1) for headwise gating.
                A head dimension of 1 is used when scores are shared.
        """

        B, n, _ = X.shape

        # Compute gate pre-activations.
        if self.input_dependent:
            z = self.W_theta(X)
        else:
            # Repeat the fixed learnable gate across all tokens and batches.
            z = self.theta.view(1, 1, -1).expand(B, n, -1)

        # Determine the number of scores assigned to each head.
        scores_per_head = z.size(-1) // self.h

        # Reshape the scores into separate attention heads.
        z = z.reshape(
            B, n, self.h, scores_per_head
        ).transpose(1, 2)

        # Convert pre-activations into gating scores.
        s = gate_activation(z, self.act)

        # Share scores across heads by averaging over the head dimension.
        if self.shared:
            s = s.mean(dim=1, keepdim=True)

        return s

    def forward(self, Y, X):
        """
        Apply gating to the attention output.

        Args:
            Y: Attention output of shape (B, h, n, d_k).
            X: Input tensor of shape (B, n, d_model).

        Returns:
            Gated attention output with shape (B, h, n, d_k).
        """

        # Compute the gating scores.
        s = self.score(X)

        # Store detached scores for analysis and evaluation.
        self.last_score = s.detach()

        # Apply multiplicative or additive gating.
        if self.additive:
            return Y + s
        else:
            return Y * s

# Step 7 - GatedAttention
class GatedAttention(Attention):
    """
    Multi-head attention with an optional gating mechanism.

    Supported gate positions:
        G1: SDPA output (recommended position).
        G2: Value projections.
        G3: Key projections.
        G4: Query projections.
        G5: Final output after the output projection.

    All gate scores are computed from the original layer input X.
    """

    def __init__(self, d_model, h, position=None, head_norm=False, **gate_kwargs):
        super().__init__(d_model, h)

        # Validate the requested gate position.
        valid_positions = (None, "G1", "G2", "G3", "G4", "G5")

        if position not in valid_positions:
            raise ValueError(
                f"Invalid gate position: {position}. "
                f"Choose from {valid_positions}."
            )

        self.position = position

        # Initialize the gate according to its selected position.
        if position is None:
            self.gate = None

        elif position == "G5":
            # G5 operates on the complete output as a single head.
            self.gate = Gate(
                d_model,
                1,
                d_model,
                **gate_kwargs
            )

        else:
            # G1-G4 operate independently on the original attention heads.
            self.gate = Gate(
                d_model,
                h,
                self.d_k,
                **gate_kwargs
            )

        # Optionally normalize each attention head independently.
        self.head_norm = RMSNorm(self.d_k) if head_norm else None

        # Store intermediate tensors for analysis and evaluation.
        self.last_Y = None
        self.last_Y_gated = None

    def forward(self, X):
        """
        Apply multi-head attention with the selected gating position.

        Args:
            X: Input tensor of shape (B, n, d_model).

        Returns:
            O: Output tensor of shape (B, n, d_model).

        Stores:
            last_S: Attention scores of shape (B, h, n, n).
            last_Y: Raw SDPA output of shape (B, h, n, d_k).
            last_Y_gated: Post-normalization and G1-gating representation.
        """

        # Project the input into queries, keys, and values.
        Q = self.split(self.W_Q(X))
        K = self.split(self.W_K(X))
        V = self.split(self.W_V(X))

        # G4: Apply gating to queries.
        if self.position == "G4":
            Q = self.gate(Q, X)

        # G3: Apply gating to keys.
        if self.position == "G3":
            K = self.gate(K, X)

        # G2: Apply gating to values.
        if self.position == "G2":
            V = self.gate(V, X)

        # Compute causal scaled dot-product attention.
        Y, S = sdpa(Q, K, V)

        # Store attention scores and the raw SDPA output.
        self.last_S = S.detach()
        self.last_Y = Y.detach()

        # Optionally apply RMS normalization to each attention head.
        if self.head_norm is not None:
            Y = self.head_norm(Y)

        # G1: Apply gating to the SDPA output before concatenation.
        if self.position == "G1":
            Y = self.gate(Y, X)

        # Store the representation after optional head normalization
        # and G1 gating, but before concatenating the heads.
        self.last_Y_gated = Y.detach()

        # Merge all attention heads and apply the output projection.
        O = self.W_O(self.merge(Y))

        # G5: Apply gating to the final projected output.
        if self.position == "G5":
            O = self.gate(O.unsqueeze(1), X).squeeze(1)

        return O

# Step 8 - Block
import torch.nn.functional as F


class Block(nn.Module):
    """
    Pre-normalization Transformer block with gated multi-head attention.

    Architecture:
        x1  = x + Attention(RMSNorm(x))
        out = x1 + FFN(RMSNorm(x1))

    When match_params=True, the feed-forward width is reduced
    to compensate for additional attention and gating parameters.
    """

    def __init__(
        self,
        d_model,
        h,
        d_ff,
        position=None,
        match_params=True,
        **attn_kwargs
    ):
        super().__init__()

        # First RMSNorm followed by gated multi-head attention.
        self.norm1 = RMSNorm(d_model)
        self.attn = GatedAttention(
            d_model,
            h,
            position,
            **attn_kwargs
        )

        # Calculate the additional attention parameters beyond
        # the four standard d_model x d_model projection matrices.
        added = (
            sum(p.numel() for p in self.attn.parameters())
            - 4 * d_model ** 2
        )

        # Reduce the FFN width to approximately preserve the
        # parameter count of the original ungated Transformer block.
        if match_params:
            d_ff = d_ff - math.ceil(
                added / (2 * d_model)
            )

        # Second RMSNorm and feed-forward network.
        self.norm2 = RMSNorm(d_model)

        self.fc1 = nn.Linear(
            d_model,
            d_ff,
            bias=False
        )

        self.fc2 = nn.Linear(
            d_ff,
            d_model,
            bias=False
        )

    def forward(self, x):
        """
        Apply pre-normalized gated attention and feed-forward layers.

        Args:
            x: Input tensor of shape (B, n, d_model).

        Returns:
            Output tensor of shape (B, n, d_model).
        """

        # Pre-normalization followed by attention and residual connection.
        x1 = x + self.attn(self.norm1(x))

        # Pre-normalization followed by GELU feed-forward network.
        out = x1 + self.fc2(
            F.gelu(
                self.fc1(self.norm2(x1))
            )
        )

        return out

# Step 9 - GatedGPT
class GatedGPT(nn.Module):
    """
    Small decoder-only language model built from pre-norm Transformer blocks.

    Architecture:
        Token Embedding + Positional Embedding
        -> Transformer Blocks
        -> Final RMSNorm
        -> Language Model Head

    Stores the detached hidden state after every Transformer block.
    """

    def __init__(
        self,
        vocab_size,
        n_ctx,
        d_model,
        n_layers,
        h,
        d_ff,
        position=None,
        **block_kwargs
    ):
        super().__init__()

        # Learned token and positional embeddings.
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(n_ctx, d_model)

        # Stack the requested number of Transformer blocks.
        self.blocks = nn.ModuleList([
            Block(
                d_model,
                h,
                d_ff,
                position,
                **block_kwargs
            )
            for _ in range(n_layers)
        ])

        # Final normalization and independent language-model head.
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        # Initialize every Linear and Embedding weight from N(0, 0.02).
        # RMSNorm weights and input-independent gate parameters
        # retain their original initialization.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.02
                )

        # Stores the detached output of every Transformer block.
        self.last_hidden = []

    def forward(self, idx):
        """
        Generate vocabulary logits for an input token sequence.

        Args:
            idx: Integer tensor of shape (B, n), where n <= n_ctx.

        Returns:
            logits: Tensor of shape (B, n, vocab_size).

        Also stores:
            self.last_hidden: A list containing one detached hidden-state
            tensor of shape (B, n, d_model) per Transformer block.
        """

        B, n = idx.shape

        # Ensure the input sequence does not exceed the context length.
        if n > self.pos_emb.num_embeddings:
            raise ValueError(
                f"Sequence length {n} exceeds the maximum "
                f"context length {self.pos_emb.num_embeddings}."
            )

        # Create position indices: 0, 1, ..., n-1.
        positions = torch.arange(n, device=idx.device)

        # Combine token embeddings with learned positional embeddings.
        x = self.tok_emb(idx) + self.pos_emb(positions)

        # Create a fresh list for the hidden states of this forward pass.
        hidden_states = []

        # Pass the hidden representation through every Transformer block.
        for block in self.blocks:
            x = block(x)

            # Store a detached copy of the block's output.
            hidden_states.append(x.detach())

        # Save all intermediate hidden states.
        self.last_hidden = hidden_states

        # Normalize the final hidden representation and project it
        # into vocabulary-sized logits.
        logits = self.lm_head(self.norm_f(x))

        return logits

# Step 10 - first_token_share
def first_token_share(S):
    """
    Calculate the mean attention weight allocated to the first token.

    Args:
        S: Attention scores of shape (..., n, n).

    Returns:
        float: Mean attention weight on token 0 across all
               leading dimensions and query positions.
    """

    # Extract attention weights assigned to the first token
    # across every query position and leading dimension.
    first_token_weights = S[..., :, 0]

    # Compute the overall mean and convert it to a Python float.
    return first_token_weights.mean().item()

# Step 11 - max_activation
def max_activation(hiddens):
    """
    Measure the maximum absolute hidden-state activation per layer.

    Args:
        hiddens: List of tensors containing the hidden states
                 output by each Transformer layer.

    Returns:
        per_layer: List of Python floats, each representing the
                   maximum absolute activation in that layer.
        mean: Python float representing the mean maximum activation
              across all layers.
    """

    # Calculate the maximum absolute activation for each layer.
    per_layer = [
        h.abs().max().item()
        for h in hiddens
    ]

    # Calculate the mean of the maximum activations across layers.
    mean = sum(per_layer) / len(per_layer) if per_layer else 0.0

    return per_layer, mean

# Step 12 - gate_stats
def gate_stats(Y, score, threshold=1e-2):
    """
    Measure gate-score statistics and the sparsity induced
    in the scaled dot-product attention output.

    Args:
        Y: SDPA output before gating, typically of shape
           (B, h, n, d_k).
        score: Gating scores broadcastable to the shape of Y.
        threshold: Absolute-value threshold used to measure sparsity.

    Returns:
        dict: Python floats containing:
            mean_score: Mean gating score.
            below_half: Fraction of scores strictly below 0.5.
            sparsity_before: Fraction of near-zero values in Y.
            sparsity_after: Fraction of near-zero values in Y * score.
            sparsity_mean_scaled: Fraction of near-zero values in
                                  Y * mean_score.
    """

    # Expand gating scores to match the complete SDPA output shape.
    # This ensures that every element of Y has a corresponding score.
    score = torch.broadcast_to(score, Y.shape)

    # Calculate the mean gating score across all elements.
    mean_score = score.mean()

    # Measure the fraction of gating scores strictly below 0.5.
    below_half = (score < 0.5).float().mean()

    # Measure the fraction of near-zero SDPA output values before gating.
    sparsity_before = (Y.abs() < threshold).float().mean()

    # Apply the elementwise gate and measure the resulting sparsity.
    gated_Y = Y * score
    sparsity_after = (gated_Y.abs() < threshold).float().mean()

    # Scale the original SDPA output by the global mean gating score.
    mean_scaled_Y = Y * mean_score
    sparsity_mean_scaled = (
        mean_scaled_Y.abs() < threshold
    ).float().mean()

    # Return all measurements as standard Python floats.
    return {
        "mean_score": mean_score.item(),
        "below_half": below_half.item(),
        "sparsity_before": sparsity_before.item(),
        "sparsity_after": sparsity_after.item(),
        "sparsity_mean_scaled": sparsity_mean_scaled.item()
    }

# Step 13 - lr_at
def lr_at(step, max_lr, warmup, total, min_lr=0.0):
    """
    Calculate the learning rate for a given training update.

    The schedule consists of:
        1. Linear warm-up during the first `warmup` updates.
        2. Cosine decay from max_lr to min_lr afterward.

    Args:
        step: Current update number, starting from 0.
        max_lr: Maximum learning rate.
        warmup: Number of warm-up updates.
        total: Total number of training updates.
        min_lr: Minimum learning rate after cosine decay.

    Returns:
        float: Learning rate for the specified update.
    """

    # Phase 1: Linear warm-up.
    if step < warmup:
        return max_lr * (step + 1) / warmup

    # Phase 2: Calculate progress through cosine decay.
    progress = (step - warmup) / max(1, total - warmup)

    # Cosine decay from max_lr to min_lr.
    lr = min_lr + 0.5 * (max_lr - min_lr) * (
        1 + math.cos(math.pi * progress)
    )

    return float(lr)

# Step 14 - train
def train(model, data, n_steps, batch_size, max_lr, warmup,
          min_lr=0.0, generator=None):
    """
    Train a language model using AdamW and a warm-up/cosine
    learning-rate schedule.

    Args:
        model: Language model to train.
        data: Integer tensor of shape (rows, n_ctx), containing
              one token sequence per row.
        n_steps: Total number of training updates.
        batch_size: Number of sequences per batch.
        max_lr: Maximum learning rate.
        warmup: Number of warm-up updates.
        min_lr: Minimum learning rate for cosine decay.
        generator: Optional torch.Generator for reproducible
                   batch sampling.

    Returns:
        losses: List of Python floats containing the training
                loss for each update. Training stops early if
                a non-finite loss is encountered.
    """

    # Set the model to training mode.
    model.train()

    # Initialize the AdamW optimizer with default settings.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr
    )

    # Store the training loss after every update.
    losses = []

    # Main training loop.
    for step in range(n_steps):

        # Calculate the learning rate for the current update.
        current_lr = lr_at(
            step,
            max_lr,
            warmup,
            n_steps,
            min_lr
        )

        # Update the learning rate of every optimizer parameter group.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # Draw a random batch of token sequences.
        idx = get_batch(data, batch_size, generator)

        # Prepare inputs and next-token prediction targets.
        inputs = idx[:, :-1]
        targets = idx[:, 1:]

        # Forward pass: obtain vocabulary logits.
        logits = model(inputs)

        # Calculate mean cross-entropy loss over all positions.
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1)
        )

        # Convert the loss into a Python float and record it.
        loss_value = loss.item()
        losses.append(loss_value)

        # Stop training immediately if the loss is NaN or infinite.
        if not math.isfinite(loss_value):
            break

        # Clear previously accumulated gradients.
        optimizer.zero_grad()

        # Backpropagate the loss.
        loss.backward()

        # Update model parameters using AdamW.
        optimizer.step()

    return losses

