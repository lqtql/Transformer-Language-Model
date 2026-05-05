import os
import math
from collections.abc import Callable
from typing import IO, BinaryIO, Iterable, Optional, Any

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
from einops import rearrange, einsum


class Linear(nn.Module):
    """
    A standard linear transformation layer.

    Applies a linear transformation to the incoming data: y = xA^T.
    Initializes weights using a truncated normal distribution.

    Args:
        in_features (int): Size of each input sample.
        out_features (int): Size of each output sample.
        weights (torch.Tensor | None, optional): Pre-trained weights to initialize the layer. Defaults to None.
        device (torch.device | None, optional): The device to store the weights on. Defaults to None.
        dtype (torch.dtype | None, optional): The data type of the weights. Defaults to None.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weights: torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        sigma = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma)
        
        if weights is not None:
            with torch.no_grad():
                self.weight.copy_(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., d_in]
        # self.weight: [d_out, d_in]
        # output: [..., d_out]
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    """
    A simple lookup table that stores embeddings of a fixed dictionary and size.

    Args:
        num_embeddings (int): Size of the dictionary of embeddings (vocab_size).
        embedding_dim (int): The size of each embedding vector (d_model).
        weights (torch.Tensor | None, optional): Pre-trained embeddings. Defaults to None.
        device (torch.device | None, optional): The device to store the weights on. Defaults to None.
        dtype (torch.dtype | None, optional): The data type of the weights. Defaults to None.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        weights: torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)
        
        if weights is not None:
            with torch.no_grad():
                self.weight.copy_(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len]
        # output: [batch_size, seq_len, embedding_dim]
        return self.weight[x]


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Normalizes the input tensor using the root mean square of its elements along the last dimension.

    Args:
        d_model (int): The dimension of the input and output features.
        eps (float, optional): A value added to the denominator for numerical stability. Defaults to 1e-5.
        weights (torch.Tensor | None, optional): Pre-trained scale weights. Defaults to None.
        device (torch.device | None, optional): The device to store the weights on. Defaults to None.
        dtype (torch.dtype | None, optional): The data type of the weights. Defaults to None.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        weights: torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((d_model,), device=device, dtype=dtype))
        
        if weights is not None:
            with torch.no_grad():
                self.weight.copy_(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        in_dtype = x.dtype
        x = x.to(torch.float32)
        
        # rms: [batch_size, seq_len, 1]
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        
        # result: [batch_size, seq_len, d_model]
        result = x / rms * self.weight
        return result.to(in_dtype)


class SwiGLU(nn.Module):
    """
    Swish-Gated Linear Unit (SwiGLU) Feed-Forward Network.

    Implements a feed-forward network with the SwiGLU activation function.
    
    Args:
        d_model (int): The dimensionality of the input and output (embedding dimension).
        d_ff (int): The dimensionality of the hidden intermediate layer.
        w1_weights (torch.Tensor | None, optional): Pre-trained weights for w1. Defaults to None.
        w2_weights (torch.Tensor | None, optional): Pre-trained weights for w2. Defaults to None.
        w3_weights (torch.Tensor | None, optional): Pre-trained weights for w3. Defaults to None.
        device (torch.device | None, optional): Compute device. Defaults to None.
        dtype (torch.dtype | None, optional): Data type. Defaults to None.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        w1_weights: torch.Tensor | None = None,
        w2_weights: torch.Tensor | None = None,
        w3_weights: torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, w1_weights, device, dtype)
        self.w2 = Linear(d_ff, d_model, w2_weights, device, dtype)
        self.w3 = Linear(d_model, d_ff, w3_weights, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        # w1(x): [batch_size, seq_len, d_ff]
        # w3(x): [batch_size, seq_len, d_ff]
        # output: [batch_size, seq_len, d_model]
        return self.w2(self.SiLU(self.w1(x)) * self.w3(x))

    def SiLU(self, in_features: torch.Tensor) -> torch.Tensor:
        # in_features: [batch_size, seq_len, d_ff]
        return in_features * torch.sigmoid(in_features)


class RoPE(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Encodes absolute positional information via rotation matrices.

    Args:
        theta (float): Base frequency parameter for rotary encodings.
        d_k (int): The dimensionality of each attention head.
        max_seq_len (int): Maximum sequence length to cache frequencies for.
        device (torch.device | None, optional): Compute device. Defaults to None.
    """

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        powers = torch.arange(0, d_k, 2, device=device) / d_k
        freqs = 1.0 / theta ** powers
        t = torch.arange(max_seq_len, device=device).float()
        
        # freqs: [max_seq_len, d_k // 2]
        freqs = einsum(t, freqs, "i, j -> i j")
        self.register_buffer("cos", torch.cos(freqs), persistent=False)
        self.register_buffer("sin", torch.sin(freqs), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, num_heads, seq_len, d_k]
        # token_positions: [seq_len]
        
        # cos / sin: [seq_len, d_k // 2]
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        
        # x_pairs: [batch_size, num_heads, seq_len, d_k // 2, 2]
        x_pairs = rearrange(x, "... seq_len (d1 d2) -> ... seq_len d1 d2", d2=2)
        
        # x0 / x1: [batch_size, num_heads, seq_len, d_k // 2]
        x0 = x_pairs[..., 0]
        x1 = x_pairs[..., 1]
        
        x0_new = cos * x0 - sin * x1
        x1_new = sin * x0 + cos * x1
        
        # out: [batch_size, num_heads, seq_len, d_k]
        out = rearrange(torch.stack((x0_new, x1_new), dim=-1), "... seq_len d1 d2 -> ... seq_len (d1 d2)")
        return out


class Softmax(nn.Module):
    """Numerically stable custom Softmax implementation."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        # x: [batch_size, num_heads, seq_len_q, seq_len_k]
        x_max = x.max(dim=dim, keepdim=True).values
        x = x - x_max
        x_exp = x.exp()
        x_exp_sum = x_exp.sum(dim=dim, keepdim=True)
        return x_exp / x_exp_sum


class ScaledDotProductAttention(nn.Module):
    """
    Computes Scaled Dot-Product Attention.
    """

    def __init__(self) -> None:
        super().__init__()
        self.softmax = Softmax()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Q, K: [batch_size, num_heads, seq_len_q, d_k]
        # V: [batch_size, num_heads, seq_len_k, d_v]
        d_k = Q.size(-1)
        
        # scores: [batch_size, num_heads, seq_len_q, seq_len_k]
        scores = einsum(Q, K, "... seq_len_q d_k, ... seq_len_k d_k -> ... seq_len_q seq_len_k") / math.sqrt(d_k)
        
        if mask is not None:
            # Apply causal mask
            scores = scores.masked_fill(mask == False, float("-inf"))
            
        scores = self.softmax(scores, -1)
        
        # attention: [batch_size, num_heads, seq_len_q, d_v]
        attention = einsum(scores, V, "... seq_len_q seq_len, ... seq_len d_v -> ... seq_len_q d_v")
        return attention


class MultiheadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism with optional Rotary Position Embeddings (RoPE).

    Args:
        d_model (int): Total dimension of the model.
        num_heads (int): Number of parallel attention heads.
        W_O, W_Q, W_K, W_V (torch.Tensor | None): Optional pre-trained projection matrices.
        max_seq_len (int | None): Maximum sequence length for RoPE initialization.
        theta (float | None): Base frequency for RoPE.
        device (torch.device | None): Compute device.
        dtype (torch.dtype | None): Data type.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        W_O: torch.Tensor | None = None,
        W_Q: torch.Tensor | None = None,
        W_K: torch.Tensor | None = None,
        W_V: torch.Tensor | None = None,
        max_seq_len: int | None = None,
        theta: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads."
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.rope = None
        
        if max_seq_len is not None and theta is not None:
            self.rope = RoPE(theta, self.d_k, max_seq_len, device)
            
        self.attention = ScaledDotProductAttention()
        self.device = device
        
        self.W_O = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_Q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_K = Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_V = Linear(d_model, d_model, device=device, dtype=dtype)
        
        if W_O is not None:
            self.W_O = Linear(d_model, d_model, W_O, device=device, dtype=dtype)
        if W_Q is not None:
            self.W_Q = Linear(d_model, d_model, W_Q, device=device, dtype=dtype)
        if W_K is not None:
            self.W_K = Linear(d_model, d_model, W_K, device=device, dtype=dtype)
        if W_V is not None:
            self.W_V = Linear(d_model, d_model, W_V, device=device, dtype=dtype)

    def forward(
        self,
        in_features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # in_features: [batch_size, seq_len, d_model]
        
        # Q / K / V: [batch_size, num_heads, seq_len, d_k]
        Q = rearrange(self.W_Q(in_features), "batch_size seq_len (num_heads d_k) -> batch_size num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(self.W_K(in_features), "batch_size seq_len (num_heads d_k) -> batch_size num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(self.W_V(in_features), "batch_size seq_len (num_heads d_v) -> batch_size num_heads seq_len d_v", num_heads=self.num_heads)
        
        seq_len = Q.size(-2)
        
        if self.rope is not None:
            # token_positions: [seq_len]
            token_positions = torch.arange(seq_len, device=self.device)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)
            
        if mask is None:
            # mask: [seq_len, seq_len]
            mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device), diagonal=1) == 0
            
        # attention: [batch_size, num_heads, seq_len, d_v]
        attention = self.attention(Q, K, V, mask)
        
        # attention flattened: [batch_size, seq_len, d_model]
        attention = rearrange(attention, "batch_size num_heads seq_len d_v -> batch_size seq_len (num_heads d_v)")
        
        # out: [batch_size, seq_len, d_model]
        out = self.W_O(attention)
        return out


class TransformerBlock(nn.Module):
    """
    A single Transformer layer (block) using Pre-Norm architecture.

    Contains Multi-Head Self-Attention, SwiGLU FFN, and RMSNorm components
    with residual connections.

    Args:
        d_model (int): Dimension of the features.
        num_heads (int): Number of attention heads.
        d_ff (int): Hidden dimension size in the Feed Forward Network.
        max_seq_len (int | None): Maximum context length for RoPE.
        theta (float | None): Base frequency for RoPE.
        weights (dict[str, torch.Tensor] | None): Dictionary mapping parameter names to pre-trained weights.
        device (torch.device | None): Compute device.
        dtype (torch.dtype | None): Data type.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        weights: dict[str, torch.Tensor] | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # Fallback to empty dict to safely use .get() later
        weights = weights or {}
        
        self.rmsnorm1 = RMSNorm(d_model, weights=weights.get("ln1.weight"), device=device, dtype=dtype)
        self.rmsnorm2 = RMSNorm(d_model, weights=weights.get("ln2.weight"), device=device, dtype=dtype)
        
        self.multiheadattention = MultiheadSelfAttention(
            d_model, num_heads,
            W_O=weights.get("attn.output_proj.weight"),
            W_Q=weights.get("attn.q_proj.weight"),
            W_K=weights.get("attn.k_proj.weight"),
            W_V=weights.get("attn.v_proj.weight"),
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype,
        )
        
        self.swiglu = SwiGLU(
            d_model, d_ff,
            w1_weights=weights.get("ffn.w1.weight"),
            w2_weights=weights.get("ffn.w2.weight"),
            w3_weights=weights.get("ffn.w3.weight"),
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        
        # Attention sub-layer with residual
        # self.rmsnorm1(x) -> [batch_size, seq_len, d_model]
        # multiheadattention(...) -> [batch_size, seq_len, d_model]
        x = x + self.multiheadattention(self.rmsnorm1(x))
        
        # Feed-forward sub-layer with residual
        # self.rmsnorm2(x) -> [batch_size, seq_len, d_model]
        # swiglu(...) -> [batch_size, seq_len, d_model]
        x = x + self.swiglu(self.rmsnorm2(x))
        
        return x


class TransformerLM(nn.Module):
    """
    A complete Decoder-only Transformer Language Model.

    Args:
        vocab_size (int): Size of the vocabulary.
        context_length (int): The maximum sequence length the model will evaluate.
        num_layers (int): Number of Transformer blocks.
        d_model (int): Dimensionality of the model representations.
        num_heads (int): Number of attention heads.
        d_ff (int): Dimensionality of the FFN hidden states.
        rope_theta (float): Base frequency for Rotary Embeddings. Defaults to 10000.0.
        weights (dict[str, torch.Tensor] | None): Dict of pre-trained state_dict.
        device (torch.device | None): Compute device.
        dtype (torch.dtype | None): Data type.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        weights: dict[str, torch.Tensor] | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if weights is None:
            weights = {}
            
        self.embedding = Embedding(vocab_size, d_model, weights.get("token_embeddings.weight"), device, dtype)
        
        blocks = []
        for i in range(num_layers):
            layer_weights = {}
            prefix = f"layers.{i}."
            if weights:
                for k, v in weights.items():
                    if k.startswith(prefix):
                        new_k = k[len(prefix):]
                        layer_weights[new_k] = v
            block = TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta, layer_weights, device, dtype)
            blocks.append(block)
            
        self.lm = nn.ModuleList(blocks)
        self.rmsnorm = RMSNorm(d_model, weights=weights.get("ln_final.weight"), device=device, dtype=dtype)
        self.linear = Linear(d_model, vocab_size, weights.get("lm_head.weight"), device, dtype)

    def forward(self, in_indices: torch.Tensor) -> torch.Tensor:
        # in_indices: [batch_size, seq_len]
        
        # x: [batch_size, seq_len, d_model]
        x = self.embedding(in_indices)
        
        # Block representations: [batch_size, seq_len, d_model]
        for block in self.lm:
            x = block(x)
            
        # x: [batch_size, seq_len, d_model]
        x = self.rmsnorm(x)
        
        # x: [batch_size, seq_len, vocab_size]
        x = self.linear(x)
        return x


class CrossEntropy(nn.Module):
    """
    Numerically stable custom Cross Entropy Loss calculation.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # logits: [batch_size, vocab_size] (or [batch_size * seq_len, vocab_size])
        # targets: [batch_size] (or [batch_size * seq_len])
        
        # Numerical stability shift
        logits_max = torch.max(logits, dim=-1, keepdim=True).values
        logits = logits - logits_max
        
        # log_sum_exp: [batch_size]
        log_sum_exp = torch.log(logits.exp().sum(dim=-1))
        
        # targets: [batch_size, 1]
        targets = rearrange(targets, "... -> ... 1")
        
        # target_logits: [batch_size, 1]
        target_logits = torch.gather(logits, -1, targets)
        
        # target_logits: [batch_size]
        target_logits = rearrange(target_logits, "... 1 -> ...")
        
        # Calculate NLL
        out = log_sum_exp - target_logits
        return torch.mean(out)


class SGD(torch.optim.Optimizer):
    """
    Custom implementation of Stochastic Gradient Descent.
    """

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float = 1e-3) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss


class AdamW(torch.optim.Optimizer):
    """
    Custom implementation of AdamW optimizer.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
            
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                m = state["m"]
                v = state["v"]
                t = state["t"]
                grad = p.grad.data

                lr_t = lr * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)
                
                # Weight decay
                p.data -= lr * weight_decay * p.data
                
                # Momentum estimation
                m = betas[0] * m + (1 - betas[0]) * grad
                v = betas[1] * v + (1 - betas[1]) * (grad ** 2)
                
                # Parameter update
                p.data -= lr_t * m / (torch.sqrt(v) + eps)

                state["m"] = m
                state["v"] = v
                state["t"] = t + 1

        return loss


def LearningRateSchedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    Computes a learning rate utilizing a linear warmup and a cosine decay schedule.
    """
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    elif warmup_iters <= it <= cosine_cycle_iters:
        return min_learning_rate + (max_learning_rate - min_learning_rate) / 2 * (
            1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)
        )
    else:
        return min_learning_rate


def GradientClipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float
) -> Iterable[torch.nn.Parameter]:
    """
    Clips the gradient L2 norm of an iterable of parameters in-place.
    """
    l2_norm = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        grad = p.grad.data
        l2_norm += grad.pow(2).sum()

    l2_norm = l2_norm ** 0.5
    if l2_norm >= max_l2_norm:
        scaled = max_l2_norm / (l2_norm + 1e-6)  # 1e-6 added for numeric stability
        for p in parameters:
            if p.grad is None:
                continue
            p.grad.data *= scaled

    return parameters


def DataLoading(
    dataset: NDArray,
    batch_size: int,
    context_length: int,
    device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly samples sequences from a dataset array to construct an input and target batch.
    """
    max_idx = len(dataset) - context_length
    random_idx = torch.randint(0, max_idx, (batch_size,)).tolist()
    
    inputs = torch.stack([
        torch.from_numpy(dataset[idx : idx + context_length].astype(np.int64))
        for idx in random_idx
    ])

    targets = torch.stack([
        torch.from_numpy(dataset[idx + 1 : idx + context_length + 1].astype(np.int64))
        for idx in random_idx
    ])

    return inputs.to(device), targets.to(device)


def SaveCheckpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes]
) -> None:
    """
    Serializes and saves model and optimizer state dictionaries.
    """
    obj = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(obj, out)


def LoadCheckpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> Any:
    """
    Loads saved model and optimizer states.

    Returns:
        The training iteration at which the checkpoint was saved.
    """
    obj = torch.load(src)
    model.load_state_dict(obj.get("model"))
    if optimizer is not None:
        optimizer.load_state_dict(obj.get("optimizer"))
    return obj.get("iteration")