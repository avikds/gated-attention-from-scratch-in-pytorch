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

