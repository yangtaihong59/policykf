"""Grouped parameters for homogeneous candidates; wraps core.net without duplicating network or KF math.

core.run still receives [N*B, T, ...] with candidate major and trajectory minor; only the network call
uses vmap to restore [N, B, ...]. Optimizers hold shared-storage views of slice i per parameter so states remain independent.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from policykf.core.net import NetOut, PolicyKFNet, net_from_config


class _GRUCellForVmap(nn.GRUCell):
    """Replace only the op on the meta template: reuse PyTorch's GRU decomposition without copying gate formulas.

    PyTorch 2.7 aten::gru_cell lacks a vmap batching rule and falls back per candidate; its decomposition uses only
    batched linear and elementwise primitives. Regular core.net continues to call standard GRUCell.
    """

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        from torch._decomp.decompositions import gru_cell_data

        return gru_cell_data(x, h, self.weight_ih, self.bias_ih, self.weight_hh, self.bias_hh)


class EnsembleNet(nn.Module):
    """Group of candidates with identical architecture; flattens batch axis without mixing member parameters or hidden states."""

    def __init__(self, models: list[PolicyKFNet]) -> None:
        super().__init__()
        if not models:
            raise ValueError("Ensemble group cannot be empty")
        first = models[0]
        if any(m.config() != first.config() or m.r_train != first.r_train for m in models):
            raise ValueError(
                "Can only pack networks with identical architecture, feature reference, and nominal training R"
            )
        params, buffers = stack_module_state(models)
        self.names = tuple(params)
        self.weights = nn.ParameterList([nn.Parameter(p) for p in params.values()])
        self.buffer_names = tuple(buffers)
        for i, value in enumerate(buffers.values()):
            self.register_buffer(f"buffer_{i}", value)
        # Template holds structure only; never register its parameters into the real core/graph parameter list.
        template = deepcopy(first).to("meta")
        # Parameter names/layout are unchanged so functional_call injects real checkpoint weights.
        for parent in list(template.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.GRUCell):
                    parent.add_module(
                        name,
                        _GRUCellForVmap(
                            child.input_size, child.hidden_size, bias=child.bias, device="meta"
                        ),
                    )
        object.__setattr__(self, "template", template)
        self.count, self.net_config = len(models), first.config()
        for key in (
            "hidden",
            "layers",
            "cal_hidden",
            "bias_clip",
            "feature_p_ref_diag",
            "loss_mse_reference",
            "actuator_mask",
            "radar",
            "r_train",
        ):
            setattr(self, key, getattr(first, key))

    def config(self) -> dict:
        """Original member checkpoint config, keeping executor details out of network config."""
        return dict(self.net_config)

    def init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        if batch % self.count:
            raise ValueError("Flattened batch size must be divisible by candidate count")
        return torch.zeros(batch, self.layers * self.hidden, dtype=torch.float32, device=device)

    def forward(self, feat: torch.Tensor, h: torch.Tensor) -> tuple[NetOut, torch.Tensor]:
        if feat.shape[0] % self.count:
            raise ValueError("Flattened batch size must be divisible by candidate count")
        params = dict(zip(self.names, self.weights, strict=True))
        buffers = {k: getattr(self, f"buffer_{i}") for i, k in enumerate(self.buffer_names)}

        def member(p, b, x, hidden):
            out, nxt = functional_call(self.template, (p, b), (x, hidden), strict=True)
            return out.log_lam, out.log_alpha, out.db_tilde, out.log_s, out.log_gamma, nxt

        values = vmap(member, in_dims=(0, 0, 0, 0), randomness="error")(
            params,
            buffers,
            feat.reshape(self.count, -1, feat.shape[-1]),
            h.reshape(self.count, -1, h.shape[-1]),
        )
        flat = [v.flatten(0, 1) for v in values]
        return NetOut(*flat[:5]), flat[5]

    def parameter_views(self, index: int) -> dict[str, nn.Parameter]:
        """Leaf parameter views for independent AdamW; assigning grad and stepping updates the grouped parameter slice in-place."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        return {
            k: nn.Parameter(p[index].detach(), requires_grad=p.requires_grad)
            for k, p in zip(self.names, self.weights, strict=True)
        }

    def copy_gradients(self, index: int, views: dict[str, nn.Parameter]) -> None:
        for key, p in zip(self.names, self.weights, strict=True):
            views[key].grad = None if p.grad is None else p.grad[index]

    def member_state(self, index: int) -> dict[str, torch.Tensor]:
        return {
            k: p[index].detach().cpu().clone()
            for k, p in zip(self.names, self.weights, strict=True)
        } | {
            k: getattr(self, f"buffer_{i}")[index].detach().cpu().clone()
            for i, k in enumerate(self.buffer_names)
        }

    def member(self, index: int, device: str | torch.device = "cpu") -> PolicyKFNet:
        net = net_from_config(self.net_config)
        net.load_state_dict(self.member_state(index), strict=True)
        net.r_train = self.r_train
        return net.to(device)
