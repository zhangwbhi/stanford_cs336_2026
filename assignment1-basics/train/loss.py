import torch
import einx

def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_sum_exp = torch.logsumexp(inputs, dim=-1)
    target_logits = einx.get_at("... [s], ... -> ...", inputs, targets)
    loss = - target_logits + log_sum_exp
    return torch.mean(loss)