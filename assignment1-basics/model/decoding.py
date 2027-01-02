import torch

from model.modules import Transformer, softmax


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0) -> int:
    """Sample a token ID from 1D next-token logits. temperature == 0 means greedy."""
    if temperature == 0:
        return int(logits.argmax())
    probs = softmax(logits / temperature, -1)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_p, 0) - sorted_p < top_p  # smallest prefix with mass >= top_p
        probs = torch.zeros_like(probs).scatter_(0, order[keep], sorted_p[keep])
    return int(torch.multinomial(probs, 1))  # multinomial renormalizes


@torch.no_grad()
def generate(model: Transformer, tokenizer, prompt: str, max_new_tokens: int = 256,
             temperature: float = 1.0, top_p: float = 1.0, eos_token: str = "<|endoftext|>") -> str:
    """Complete prompt until eos_token or max_new_tokens; returns only the completion."""
    (eos_id,) = tokenizer.encode(eos_token)  # eos_token must be one of the tokenizer's special tokens
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    ids = list(prompt_ids)
    model.eval()
    for _ in range(max_new_tokens):
        x = torch.tensor(ids[-model.context_length:], device=device)[None]  # keep the last context_length tokens
        next_id = sample_next(model(x)[0, -1], temperature, top_p)
        ids.append(next_id)
        if next_id == eos_id:
            break
    return tokenizer.decode(ids[len(prompt_ids):])
