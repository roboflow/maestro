"""Sample whether optimizer steps actually move trainable weights.

When trainable weights are stored directly in fp16 or bf16, a small AdamW update can be
numerically real but round away when it is written back to the low-precision parameter. The
stored weight then remains bit-identical even though its gradient was nonzero and
``optimizer.step()`` ran. The same externally visible symptom — no weight motion — can also
come from a dead gradient path, incorrect freezing or LoRA targeting, or an optimizer that was
configured with the wrong parameter set.

This module implements an opt-in, memory-bounded diagnostic for that class of failure. At a
configured optimizer-step interval it samples a small number of flat parameter positions before
the step, restricts those positions to samples whose gradients are nonzero, and compares the
same positions immediately after the step. Standard floating-point widths are compared by
their storage bits so unchanged NaNs do not masquerade as motion. Positions are sampled
before testing for nonzero gradients; finding nonzero positions in a dense model-sized gradient
would allocate a large index tensor and defeat the memory bound. Each tensor contributes at most
``max_samples_per_tensor`` indices, one small before-snapshot, and temporary gradient/after
samples. For typical vision-language model parameter counts this keeps a probe on the order of
1 MiB rather than scaling with model size. The measured overhead is roughly 30 ms per 100
optimizer steps when probing every 100 steps, though the exact cost depends on hardware, tensor
count, and model execution.

The monitor intentionally uses PyTorch optimizer step hooks rather than Lightning batch or
zero-gradient callback hooks. Lightning's zero-gradient hook runs before backward in the
``zero_grad -> backward -> step`` sequence and does not reliably encompass the final optimizer
step. Torch's pre/post optimizer hooks bracket the actual optimizer update, including the final
step, and count real optimizer invocations rather than batches or Lightning global steps. In
automatic optimization Lightning performs backward inside the closure passed to
``optimizer.step``; therefore, when such a closure is present, the pre-hook wraps it and takes
the before-snapshot immediately after the closure returns. This preserves the true
``backward -> capture -> weight update`` ordering without depending on Lightning's final-step
callback behavior. When no closure is present (the usual manual-optimization shape), gradients
have already been computed and the pre-hook captures directly.

The diagnostic is statistical. A low moved share is strong evidence of a training problem, but
an exactly zero share is easiest to interpret at small learning rates in fp16/bf16. Sparse
gradients (for example dense embedding gradients in which only a few rows are nonzero) produce
fewer usable samples; ``nonzero_grad_share`` exposes that sampling effect instead of hiding it.
Parameters with sparse-layout gradients are skipped rather than densified, because densifying
them could allocate a model-sized tensor.
"""

from __future__ import annotations

from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import Callback
from torch.optim import Optimizer

from maestro.trainer.logger import get_maestro_logger

logger = get_maestro_logger()

_BITWISE_COMPARISON_DTYPES = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _storage_values_differ(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    bitwise_dtype = _BITWISE_COMPARISON_DTYPES.get(before.dtype)
    if bitwise_dtype is not None and before.dtype == after.dtype:
        return before.view(bitwise_dtype) != after.view(bitwise_dtype)
    return before != after


class WeightMotionMonitor(Callback):
    """Probe whether nonzero-gradient weights change across real optimizer steps.

    The monitor registers PyTorch optimizer pre/post hooks for every optimizer owned by the
    Lightning trainer. Every ``every_n_optimizer_steps`` invocations of a given optimizer, the
    pre-hook randomly samples up to ``max_samples_per_tensor`` flat positions in each trainable
    parameter, keeps only positions with nonzero gradients, and clones the corresponding weight
    values. The post-hook reads the same positions after the update and reports what fraction
    moved. Sampling uses a private CPU generator so the diagnostic does not perturb the global
    training RNG.

    Counting is independent for each optimizer. This preserves the meaning of the interval with
    gradient accumulation and avoids conflating the steps of multiple optimizers. The latest
    probe is available as ``last_report``; when several optimizers are present,
    ``last_reports`` retains the latest report per optimizer index. Reports contain only Python
    scalars and metadata, not tensors::

        {
            "optimizer_index": 0,
            "optimizer_step": 100,
            "checked": 1536,
            "moved": 1536,
            "share": 1.0,
            "sampled_candidates": 2048,
            "nonzero_gradients": 1536,
            "nonzero_grad_share": 0.75,
            "tensor_count": 2,
            "tensors": [...],
        }

    Here ``checked`` is the number of sampled positions that had nonzero gradients and were
    therefore eligible for the before/after comparison. ``share`` is ``moved / checked``.
    ``sampled_candidates`` is the number of unique candidate positions sampled before the
    nonzero-gradient filter, so ``nonzero_grad_share`` can be much below one for sparse-gradient
    tensors such as embeddings.

    Args:
        every_n_optimizer_steps: Number of actual invocations of each optimizer between probes.
            Must be positive. For example, ``100`` probes after optimizer steps 100, 200, and
            so on for that optimizer.
        max_samples_per_tensor: Maximum number of unique candidate positions sampled from one
            parameter tensor. Must be positive. Larger tensors are sampled with replacement and
            deduplicated, so the realized candidate count can be slightly smaller.
        min_moved_share: Minimum acceptable fraction of checked positions that must move. Must
            be in ``[0, 1]``. Lower moved shares produce a warning, or a ``RuntimeError`` in
            strict mode.
        strict: If true, raise ``RuntimeError`` instead of logging a warning when a probe finds
            no eligible samples or too little motion.
        seed: Seed for the private CPU random generator used to select flat parameter indices.
    """

    def __init__(
        self,
        every_n_optimizer_steps: int = 100,
        max_samples_per_tensor: int = 1024,
        min_moved_share: float = 0.01,
        strict: bool = False,
        seed: int = 0,
    ):
        if not isinstance(every_n_optimizer_steps, int) or isinstance(every_n_optimizer_steps, bool):
            raise TypeError("every_n_optimizer_steps must be an integer")
        if every_n_optimizer_steps < 1:
            raise ValueError("every_n_optimizer_steps must be at least 1")
        if not isinstance(max_samples_per_tensor, int) or isinstance(max_samples_per_tensor, bool):
            raise TypeError("max_samples_per_tensor must be an integer")
        if max_samples_per_tensor < 1:
            raise ValueError("max_samples_per_tensor must be at least 1")
        if not 0.0 <= min_moved_share <= 1.0:
            raise ValueError("min_moved_share must be in the range [0, 1]")

        self.every_n_optimizer_steps = every_n_optimizer_steps
        self.max_samples_per_tensor = max_samples_per_tensor
        self.min_moved_share = min_moved_share
        self.strict = strict
        self.seed = seed

        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(seed)
        self._step_counts: dict[int, int] = {}
        self._pending_captures: dict[int, list[dict[str, Any]]] = {}
        self._hook_handles: dict[int, list[Any]] = {}
        self._optimizers: dict[int, Optimizer] = {}
        self._optimizer_indices: dict[int, int] = {}
        self._trainer: lightning.Trainer | None = None

        self.probe_count = 0
        self.last_report: dict[str, Any] | None = None
        self.last_reports: dict[int, dict[str, Any]] = {}

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Register optimizer hooks after Lightning has constructed the optimizers."""
        self._trainer = trainer
        for optimizer_index, maybe_wrapped_optimizer in enumerate(trainer.optimizers):
            optimizer = getattr(maybe_wrapped_optimizer, "optimizer", maybe_wrapped_optimizer)
            optimizer_key = id(optimizer)
            self._optimizer_indices[optimizer_key] = optimizer_index
            self._step_counts.setdefault(optimizer_key, 0)

            if optimizer_key in self._hook_handles and self._optimizers.get(optimizer_key) is optimizer:
                continue

            pre_handle = optimizer.register_step_pre_hook(self._capture_before_optimizer_step)
            post_handle = optimizer.register_step_post_hook(self._compare_after_optimizer_step)
            self._hook_handles[optimizer_key] = [pre_handle, post_handle]
            self._optimizers[optimizer_key] = optimizer

    def teardown(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        stage: str | None = None,
    ) -> None:
        """Remove optimizer hooks and release references held by the callback."""
        for handles in self._hook_handles.values():
            for handle in handles:
                handle.remove()
        self._hook_handles.clear()
        self._pending_captures.clear()
        self._step_counts.clear()
        self._optimizer_indices.clear()
        self._optimizers.clear()
        self._trainer = None

    def _capture_before_optimizer_step(
        self,
        optimizer: Optimizer,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        optimizer_key = id(optimizer)
        next_step = self._step_counts.get(optimizer_key, 0) + 1
        if next_step % self.every_n_optimizer_steps != 0:
            return None

        closure, closure_in_kwargs = self._extract_step_closure(args=args, kwargs=kwargs)
        if closure is None:
            # Manual optimization normally calls backward before optimizer.step(), so the current
            # gradients are already visible at the start of the step.
            self._capture_optimizer_parameters(optimizer)
            return None

        def closure_with_capture(*closure_args: Any, **closure_kwargs: Any) -> Any:
            # Optimizers that invoke the closure multiple times per step (e.g. LBFGS) overwrite the
            # pending capture on each invocation; AdamW invokes it exactly once, which is what
            # maestro's recipes configure.
            result = closure(*closure_args, **closure_kwargs)
            # Lightning's automatic-optimization closure performs training, zero_grad, and backward.
            # Capture at this point: current gradients exist, but the optimizer has not yet updated
            # any parameter storage.
            self._capture_optimizer_parameters(optimizer)
            return result

        updated_args = args
        updated_kwargs = dict(kwargs)
        if closure_in_kwargs:
            updated_kwargs["closure"] = closure_with_capture
        else:
            updated_args = (args[0], closure_with_capture, *args[2:])

        return updated_args, updated_kwargs

    @staticmethod
    def _extract_step_closure(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[Any, bool]:
        if "closure" in kwargs:
            return kwargs["closure"], True
        if len(args) > 1 and callable(args[1]):
            return args[1], False
        return None, False

    def _capture_optimizer_parameters(self, optimizer: Optimizer) -> None:
        captures = []
        seen_parameters = set()
        with torch.no_grad():
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if id(parameter) in seen_parameters:
                        continue
                    seen_parameters.add(id(parameter))

                    if not parameter.requires_grad or parameter.grad is None or parameter.numel() == 0:
                        continue
                    gradient = parameter.grad
                    if gradient.layout != torch.strided or parameter.layout != torch.strided:
                        continue

                    candidate_indices = self._sample_candidate_indices(parameter)
                    sampled_gradients = torch.take(gradient.detach(), candidate_indices)
                    nonzero_indices = candidate_indices[sampled_gradients != 0]
                    before = torch.take(parameter.detach(), nonzero_indices).clone()

                    captures.append(
                        {
                            "parameter": parameter,
                            "indices": nonzero_indices,
                            "before": before,
                            "shape": tuple(parameter.shape),
                            "numel": parameter.numel(),
                            "dtype": str(parameter.dtype),
                            "device": str(parameter.device),
                            "sampled_candidates": candidate_indices.numel(),
                        }
                    )

        self._pending_captures[id(optimizer)] = captures

    def _compare_after_optimizer_step(
        self,
        optimizer: Optimizer,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        optimizer_key = id(optimizer)
        optimizer_step = self._step_counts.get(optimizer_key, 0) + 1
        self._step_counts[optimizer_key] = optimizer_step

        if optimizer_step % self.every_n_optimizer_steps != 0:
            return

        captures = self._pending_captures.pop(optimizer_key, None)
        if captures is None:
            return

        optimizer_index = self._optimizer_indices.get(optimizer_key, 0)
        report = self._build_report(captures=captures, optimizer_index=optimizer_index, optimizer_step=optimizer_step)
        self.last_report = report
        self.last_reports[optimizer_index] = report
        self.probe_count += 1

        self._log_report(report)
        self._check_report(report)

    def _sample_candidate_indices(self, parameter: torch.Tensor) -> torch.Tensor:
        numel = parameter.numel()
        if numel <= self.max_samples_per_tensor:
            return torch.arange(numel, device=parameter.device)

        sampled = torch.randint(
            high=numel,
            size=(self.max_samples_per_tensor,),
            generator=self._generator,
            device="cpu",
        )
        return torch.unique(sampled.to(parameter.device))

    def _build_report(
        self,
        captures: list[dict[str, Any]],
        optimizer_index: int,
        optimizer_step: int,
    ) -> dict[str, Any]:
        details = []
        moved_count_groups: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
        checked_total = 0
        sampled_candidates_total = 0

        with torch.no_grad():
            for capture in captures:
                parameter = capture["parameter"]
                indices = capture["indices"]
                before = capture["before"]
                checked = indices.numel()
                sampled_candidates = capture["sampled_candidates"]

                detail = {
                    "shape": capture["shape"],
                    "numel": capture["numel"],
                    "dtype": capture["dtype"],
                    "device": capture["device"],
                    "sampled_candidates": sampled_candidates,
                    "nonzero_gradients": checked,
                    "checked": checked,
                    "moved": 0,
                    "share": 0.0,
                }
                detail_index = len(details)
                details.append(detail)
                checked_total += checked
                sampled_candidates_total += sampled_candidates

                if checked == 0:
                    continue

                after = torch.take(parameter.detach(), indices)
                moved_count = _storage_values_differ(before=before, after=after).sum(dtype=torch.int64)
                moved_count_groups.setdefault(parameter.device, []).append((detail_index, moved_count))

        moved_total = 0
        for moved_counts in moved_count_groups.values():
            # Transfer one small tensor per device instead of synchronizing once per parameter.
            host_moved_counts = torch.stack([count for _, count in moved_counts]).cpu().tolist()
            for (detail_index, _), moved in zip(moved_counts, host_moved_counts):
                details[detail_index]["moved"] = int(moved)
                moved_total += int(moved)

        for detail in details:
            if detail["checked"] > 0:
                detail["share"] = detail["moved"] / detail["checked"]

        return {
            "optimizer_index": optimizer_index,
            "optimizer_step": optimizer_step,
            "checked": checked_total,
            "moved": moved_total,
            "share": moved_total / checked_total if checked_total else 0.0,
            "sampled_candidates": sampled_candidates_total,
            "nonzero_gradients": checked_total,
            "nonzero_grad_share": checked_total / sampled_candidates_total if sampled_candidates_total else 0.0,
            "tensor_count": len(details),
            "tensors": details,
        }

    def _log_report(self, report: dict[str, Any]) -> None:
        if self._trainer is None:
            return
        experiment_logger = getattr(self._trainer, "logger", None)
        if experiment_logger is None:
            return

        experiment_logger.log_metrics(
            {
                "weight_motion/share": report["share"],
                "weight_motion/nonzero_grad_share": report["nonzero_grad_share"],
                "weight_motion/checked": report["checked"],
            },
            step=report["optimizer_step"],
        )

    def _check_report(self, report: dict[str, Any]) -> None:
        if report["checked"] == 0:
            self._warn_or_raise(
                f"Weight-motion probe at optimizer step {report['optimizer_step']} checked zero sampled weights "
                "with nonzero gradients. This may indicate a dead gradient path, incorrect freezing/LoRA targeting, "
                "or an optimizer that does not own the intended trainable parameters."
            )
            return

        if report["share"] < self.min_moved_share:
            self._warn_or_raise(
                f"Weight-motion probe at optimizer step {report['optimizer_step']}: only {report['moved']}/"
                f"{report['checked']} sampled weights with nonzero gradients moved ({report['share']:.2%}), "
                f"below the configured minimum {self.min_moved_share:.2%}. If trainable weights are stored in "
                "fp16/bf16 and AdamW writes updates directly back without fp32 master weights, small updates can "
                "round away and leave stored weights bit-identical; also verify freezing/LoRA targeting and "
                "optimizer configuration."
            )

    def _warn_or_raise(self, message: str) -> None:
        if self.strict:
            raise RuntimeError(message)
        logger.warning(message)
