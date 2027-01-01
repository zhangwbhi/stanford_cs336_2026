import math
import torch
import einx

class Linear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        self._initialize_weights()
    def _initialize_weights(self) -> None:
        std = (2 / (self.in_features + self.out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einx.dot("out_feat [in_feat], ... [in_feat] -> ... out_feat", self.weight, x)


class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        self._initialize_weights()
    def _initialize_weights(self) -> None:
        std = 1.0
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return einx.get_at("[vocab_size] d_model, ...  -> ... d_model", self.weight, token_ids)

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.eps = eps
        self.d_model = d_model
        self.weight = torch.nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
    def forward(self, x: torch.Tensor)  -> torch.Tensor:
        in_type = x.dtype
        x = x.to(torch.float32)
        ms = einx.dot("... [d_model], ... [d_model] -> ...", x, x) / self.d_model
        rms = torch.sqrt(ms + self.eps)
        x = einx.multiply("... d_model, d_model -> ... d_model", x, self.weight)
        return einx.divide("... d_model, ... -> ... d_model", x, rms).to(in_type)

def SiLU(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff is not None else math.ceil(d_model * 8 / 3 / 64) * 64
        self.w1 = Linear(d_model, self.d_ff, device, dtype)
        self.w2 = Linear(self.d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, self.d_ff, device, dtype)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(SiLU(self.w1(x)) * self.w3(x))

class RoPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None) -> None:
        super().__init__()
        assert d_k % 2 == 0, f"d_k must be even, but {d_k} is passed."
        self.max_seq_len = max_seq_len
        theta_numerator = torch.arange(0, d_k, 2, device=device).float()
        inv_freqs = 1.0 / theta ** (theta_numerator / d_k)

        m = torch.arange(max_seq_len, device=device)
        freqs = einx.multiply("seq_len, d -> seq_len d", m, inv_freqs)
        freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
        self.register_buffer("freqs_complex", freqs_complex, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        in_dtype = x.dtype
        seq_len = x.size(-2)
        x_complex = torch.view_as_complex(einx.id("... (d pair) -> ... d pair", x.to(torch.float32), pair=2))
        if token_positions is not None:
            rot = einx.get_at("[seq] d, ... -> ... d", self.freqs_complex, token_positions)
        else:
            assert seq_len <= self.max_seq_len, f"seq_len {seq_len} exceeds max_seq_len {self.max_seq_len}"
            rot = self.freqs_complex[:seq_len]

        x_rotated = x_complex * rot
        x_out = torch.view_as_real(x_rotated)
        x_out = einx.id("... d pair -> ... (d pair)", x_out)
        return x_out.to(in_dtype)

def softmax(x: torch.Tensor, i: int):
    x = x - torch.max(x, dim=i, keepdim=True).values
    x = torch.exp(x)
    return x / torch.sum(x, dim=i, keepdim=True)

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    d_k = Q.size(-1)
    scaled_dot_prod = einx.dot("... seq_q [d_k], ... seq_k [d_k] -> ... seq_q seq_k", Q, K) / d_k ** 0.5
    if mask is not None:
        scaled_dot_prod = scaled_dot_prod.masked_fill(~mask, -torch.inf)
    attention = softmax(scaled_dot_prod, -1)
    return einx.dot("... seq_q seq_k, ... seq_k d_v -> ... seq_q d_v", attention, V)

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RoPE | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be multiple of num_heads!"
        self.d_model = d_model
        self.num_heads = num_heads

        self.rope = rope

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.size(-2)
        Q = einx.id("... s (h d) -> ... h s d", self.q_proj(x), h=self.num_heads)
        K = einx.id("... s (h d) -> ... h s d", self.k_proj(x), h=self.num_heads)
        V = einx.id("... s (h d) -> ... h s d", self.v_proj(x), h=self.num_heads)
        if self.rope is not None:
            if token_positions is not None:
                # (..., seq) -> (..., 1, seq): same rotation for every head
                token_positions = token_positions.unsqueeze(-2)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        attention = scaled_dot_product_attention(Q, K, V, mask)
        attention = einx.id("... head seq d_v -> ... seq (head d_v)", attention)
        return self.output_proj(attention)

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RoPE | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x




class Transformer(torch.nn.Module):
    def __init__(
            self,
            vocab_size: int,
            context_length: int,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            rope_theta: float,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        # One RoPE table shared by all layers (non-persistent buffer, so not in the state dict).
        rope = RoPE(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = torch.nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    rope=rope,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_final = RMSNorm(
            d_model=d_model,
            device=device,
            dtype=dtype,
        )
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = self.token_embeddings(x)

        for layer in self.layers:
            x = layer(x, token_positions)

        x = self.ln_final(x)
        x = self.lm_head(x)

        return x
