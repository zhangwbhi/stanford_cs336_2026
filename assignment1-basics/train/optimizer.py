from collections.abc import Callable, Iterable
from typing import Optional, Tuple
import torch
import math


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or initial value.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(self, params: Iterable[torch.nn.parameter.Parameter], lr: float = 1e-3, weight_decay: float = 0.01, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps
        }
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = closure() if closure is not None else None

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                grad = p.grad.data
                if len(state) == 0:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(grad)
                    state["v"] = torch.zeros_like(grad)

                t = state["t"]
                prev_m_t = state["m"]
                prev_v_t = state["v"]

                m_t = beta1 * prev_m_t + (1 - beta1) * grad
                v_t = beta2 * prev_v_t + (1 - beta2) * torch.square(grad)

                p.data -= lr * weight_decay * p.data
                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - (beta1**t))
                p.data -= alpha_t * m_t / (torch.sqrt(v_t) + eps)

                state["m"] = m_t
                state["v"] = v_t
                state["t"] = t + 1

        return loss

def lr_cosine_schedule(t: int, alpha_max: float, alpha_min: float, Tw: int, Tc: int) -> float:
    if t < Tw:
        return t / Tw * alpha_max
    if t >= Tc:
        return alpha_min
    return alpha_min + 0.5 * (1 + math.cos((t - Tw) / (Tc - Tw) * math.pi)) * (alpha_max - alpha_min)


def clip_gradients(params: Iterable[torch.nn.parameter.Parameter], max_norm: float):
    params_with_grad = [
        p for p in params if p.grad is not None
    ]
    if not params_with_grad:
        return

    norm = sum((p.grad.data ** 2).sum() for p in params_with_grad)
    norm = torch.sqrt(norm)

    clip_coef = min(1.0, max_norm / (norm + 1e-6))
    for p in params_with_grad:
        p.grad.data *= clip_coef