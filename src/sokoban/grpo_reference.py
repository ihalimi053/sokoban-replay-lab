"""Persistent, isolated initial-SFT reference and generated-token statistics."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

from .policies import Generation


def parameter_hash(model: Any, torch: Any) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(f"{name}:{parameter.dtype}:{tuple(parameter.shape)}".encode())
        raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def token_statistics(model: Any, generation: Generation, torch: Any) -> tuple[Any, Any]:
    """All generated tokens incl EOS; prefix is context only, never a loss target."""
    if not generation.prompt_ids or not generation.completion_ids:
        raise ValueError("Need prompt and completion")
    device = next(model.parameters()).device
    ids = torch.tensor(
        [(generation.prompt_ids + generation.completion_ids)[:-1]], dtype=torch.long, device=device
    )
    targets = torch.tensor(generation.completion_ids, dtype=torch.long, device=device)
    logits = (
        model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=len(targets),
        )
        .logits[0]
        .float()
    )
    distribution = logits.log_softmax(-1)
    logps = distribution.gather(-1, targets[:, None]).squeeze(-1)
    # Exact categorical entropy at these generated-token conditional positions.
    detached = distribution.detach()
    entropy = -(detached.exp() * detached).sum(-1)
    if not torch.isfinite(logps).all().item() or not torch.isfinite(entropy).all().item():
        raise RuntimeError("Nonfinite token statistics")
    return logps, entropy


class FrozenReference:
    def __init__(
        self, model: Any, torch: Any, initial_adapter_sha: str, anchor: Generation
    ) -> None:
        self.model, self.torch = model, torch
        self.initial_adapter_sha = initial_adapter_sha
        self.anchor = anchor
        self.model.eval()
        self.model.requires_grad_(False)
        self.weights_sha = parameter_hash(model, torch)
        with torch.no_grad():
            logps, _ = token_statistics(model, anchor, torch)
        self.anchor_logps = logps.detach().cpu().clone()

    def check(self, actor: Any, optimizer: Any) -> dict[str, Any]:
        torch = self.torch
        reference_params = list(self.model.parameters())
        actor_params = list(actor.parameters())
        if self.model.training or any(
            p.requires_grad or p.grad is not None for p in reference_params
        ):
            raise RuntimeError("Reference mode/gradient drift")
        reference_storage = {p.untyped_storage().data_ptr() for p in reference_params}
        if reference_storage & {p.untyped_storage().data_ptr() for p in actor_params}:
            raise RuntimeError("Policy/reference parameter storage aliases")
        if reference_storage & {
            p.untyped_storage().data_ptr() for g in optimizer.param_groups for p in g["params"]
        }:
            raise RuntimeError("Reference entered optimizer")
        actual_hash = parameter_hash(self.model, torch)
        if actual_hash != self.weights_sha:
            raise RuntimeError("Reference weight drift")
        with torch.no_grad():
            current, _ = token_statistics(self.model, self.anchor, torch)
        if not torch.equal(current.detach().cpu(), self.anchor_logps):
            raise RuntimeError("Reference anchor log-probability drift")
        return self.identity()

    def identity(self) -> dict[str, Any]:
        anchor = asdict(self.anchor)
        anchor["prompt_ids"] = list(self.anchor.prompt_ids)
        anchor["completion_ids"] = list(self.anchor.completion_ids)
        return {
            "initial_adapter_sha256": self.initial_adapter_sha,
            "weights_sha256": self.weights_sha,
            "anchor": anchor,
            "anchor_logps": self.anchor_logps.tolist(),
        }

    def compare_identity(self, expected: dict[str, Any]) -> None:
        if self.identity() != expected:
            raise RuntimeError("Reference changed on checkpoint resume")


def tensor_tree_hash(value: Any, torch: Any) -> str:
    """Device-independent identity for optimizer tensors/scalars, not object addresses."""
    result = hashlib.sha256()

    def visit(item: Any) -> None:
        if torch.is_tensor(item):
            result.update(f"tensor:{item.dtype}:{tuple(item.shape)}".encode())
            result.update(
                memoryview(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            )
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                result.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, list | tuple):
            for sub in item:
                visit(sub)
        else:
            result.update(repr(item).encode())

    visit(value)
    return result.hexdigest()
