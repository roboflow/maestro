"""Precision policy helpers for model loading and Lightning training."""

from dataclasses import dataclass
from typing import Literal

import torch

from maestro.trainer.logger import get_maestro_logger

ModelDtypePolicy = Literal["auto", "float32", "bfloat16", "float16"]
LightningPrecisionPolicy = Literal["auto", "32-true", "bf16-mixed"]

logger = get_maestro_logger()

_LOW_PRECISION_DTYPES = frozenset({torch.float16, torch.bfloat16})
_MODEL_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
_LIGHTNING_PRECISIONS = ("32-true", "bf16-mixed")


@dataclass(frozen=True)
class TrainableDtypeReport:
    """Dtype census for trainable model parameters.

    Counts are scalar parameter values, not parameter tensors. For example, a
    trainable ``torch.nn.Linear(2, 2)`` weight contributes four to
    ``total_parameters``. Parameters with ``requires_grad=False`` are excluded.
    """

    total_parameters: int
    low_precision_parameters: int
    dtypes: dict[torch.dtype, int]


def resolve_model_dtype(policy: ModelDtypePolicy, *, full_finetuning: bool) -> torch.dtype:
    """Resolve a model storage dtype policy to a torch dtype.

    ``auto`` selects fp32 storage for full fine-tuning so optimizer updates are
    applied to high-precision authoritative weights. For adapter-based training
    it preserves the historical bf16 base-model load.

    Args:
        policy: Requested dtype policy.
        full_finetuning: Whether all model parameters are trained directly.

    Returns:
        The resolved torch dtype.

    Raises:
        ValueError: If the policy is not recognized.
    """
    if policy == "auto":
        return torch.float32 if full_finetuning else torch.bfloat16

    try:
        return _MODEL_DTYPES[policy]
    except KeyError as error:
        valid_policies = '", "'.join(["auto", *_MODEL_DTYPES])
        raise ValueError(f'Invalid model_dtype policy "{policy}". Expected one of: "{valid_policies}".') from error


def resolve_lightning_precision(policy: LightningPrecisionPolicy, *, device: torch.device | str) -> str:
    """Resolve a Lightning precision policy for a target device.

    ``auto`` selects native bf16 mixed precision only on CUDA devices whose
    hardware supports bf16 without emulation. Every other device falls back to
    true fp32 training.

    Args:
        policy: Requested Lightning precision policy.
        device: Target training device.

    Returns:
        The Lightning precision string.

    Raises:
        ValueError: If the policy is not recognized.
    """
    if policy in _LIGHTNING_PRECISIONS:
        return policy
    if policy != "auto":
        valid_policies = '", "'.join(["auto", *_LIGHTNING_PRECISIONS])
        raise ValueError(f'Invalid precision policy "{policy}". Expected one of: "{valid_policies}".')

    device_type = device.type if hasattr(device, "type") else torch.device(device).type
    if device_type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return "bf16-mixed"
    return "32-true"


def validate_precision_configuration(
    *,
    full_finetuning: bool,
    model_dtype: ModelDtypePolicy,
    allow_low_precision_full_finetune: bool,
) -> None:
    """Validate model storage dtype suitability before loading a model.

    Args:
        full_finetuning: Whether all model parameters are trained directly.
        model_dtype: Requested model storage dtype policy.
        allow_low_precision_full_finetune: Explicit opt-in for legacy low-precision full fine-tuning.

    Raises:
        ValueError: If full fine-tuning explicitly requests fp16 or bf16 storage without the opt-in.
    """
    resolved_dtype = resolve_model_dtype(model_dtype, full_finetuning=full_finetuning)
    if not full_finetuning or allow_low_precision_full_finetune or resolved_dtype not in _LOW_PRECISION_DTYPES:
        return

    raise ValueError(
        f"Full fine-tuning with {model_dtype} parameter storage is numerically unsafe. PyTorch AdamW updates "
        "parameters in place and keeps no fp32 master copy, so small updates can round away when written back "
        "to fp16 or bf16 weights. Use model_dtype='float32' (the automatic full fine-tuning default) with "
        "precision='auto' or precision='32-true'; on CUDA hardware with native bf16 support, precision='auto' "
        "selects bf16 autocast while the authoritative weights and optimizer updates remain fp32. If memory is "
        "constrained, use LoRA or QLoRA instead. Set allow_low_precision_full_finetune=True only to explicitly "
        "reproduce the legacy low-precision behavior."
    )


def inspect_trainable_dtypes(model: torch.nn.Module) -> TrainableDtypeReport:
    """Inspect dtypes of parameters that will receive optimizer updates.

    Frozen parameters (``requires_grad=False``) are excluded, so a frozen bf16
    base model does not make a LoRA/QLoRA run look like low-precision full
    fine-tuning.

    Args:
        model: Model whose trainable parameters should be inspected.

    Returns:
        A census of trainable parameter scalar counts grouped by dtype.
    """
    dtypes: dict[torch.dtype, int] = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        dtypes[parameter.dtype] = dtypes.get(parameter.dtype, 0) + parameter.numel()

    total_parameters = sum(dtypes.values())
    low_precision_parameters = sum(count for dtype, count in dtypes.items() if dtype in _LOW_PRECISION_DTYPES)
    return TrainableDtypeReport(
        total_parameters=total_parameters,
        low_precision_parameters=low_precision_parameters,
        dtypes=dtypes,
    )


def validate_trainable_dtypes(
    model: torch.nn.Module,
    *,
    full_finetuning: bool,
    allow_low_precision_full_finetune: bool,
) -> TrainableDtypeReport:
    """Log and validate dtypes of parameters that will receive optimizer updates.

    Args:
        model: Loaded model to inspect.
        full_finetuning: Whether all model parameters are trained directly.
        allow_low_precision_full_finetune: Explicit opt-in for legacy low-precision full fine-tuning.

    Returns:
        The trainable dtype census.

    Raises:
        RuntimeError: If full fine-tuning would update fp16 or bf16 parameters without the explicit opt-in.
    """
    report = inspect_trainable_dtypes(model)
    sorted_dtypes = sorted(report.dtypes.items(), key=lambda item: str(item[0]))
    dtype_census = ", ".join(f"{dtype}: {count}" for dtype, count in sorted_dtypes)
    logger.info(
        "Trainable parameter dtype census: total=%s, low_precision=%s, dtypes={%s}",
        report.total_parameters,
        report.low_precision_parameters,
        dtype_census,
    )

    if report.low_precision_parameters == 0:
        return report

    message = (
        f"Detected {report.low_precision_parameters} trainable fp16/bf16 parameter values. PyTorch AdamW updates "
        "parameters in place and keeps no fp32 master copy, so small updates can round away in low-precision "
        "storage. Prefer fp32 authoritative weights with autocast for mixed-precision compute, or use LoRA/QLoRA "
        "when memory is constrained."
    )
    if full_finetuning and not allow_low_precision_full_finetune:
        raise RuntimeError(
            f"{message} Set allow_low_precision_full_finetune=True only to explicitly reproduce legacy behavior."
        )

    logger.warning("%s", message)
    return report
