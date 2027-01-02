import logging

import pytest
import torch
from torch.optim import AdamW

from maestro.trainer.common.precision import (
    inspect_trainable_dtypes,
    resolve_lightning_precision,
    resolve_model_dtype,
    validate_precision_configuration,
    validate_trainable_dtypes,
)


@pytest.mark.parametrize(
    ("full_finetuning", "expected_dtype"),
    [
        (True, torch.float32),
        (False, torch.bfloat16),
    ],
)
def test_resolve_model_dtype_auto(full_finetuning: bool, expected_dtype: torch.dtype) -> None:
    assert resolve_model_dtype("auto", full_finetuning=full_finetuning) == expected_dtype


@pytest.mark.parametrize(
    ("policy", "expected_dtype"),
    [
        ("float32", torch.float32),
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
    ],
)
def test_resolve_model_dtype_explicit_pass_through(policy: str, expected_dtype: torch.dtype) -> None:
    assert resolve_model_dtype(policy, full_finetuning=True) == expected_dtype
    assert resolve_model_dtype(policy, full_finetuning=False) == expected_dtype


def test_resolve_model_dtype_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Invalid model_dtype policy"):
        resolve_model_dtype("float64", full_finetuning=True)


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_resolve_lightning_precision_explicit_pass_through(precision: str) -> None:
    assert resolve_lightning_precision(precision, device=torch.device("cpu")) == precision


def test_resolve_lightning_precision_auto_cpu_uses_fp32() -> None:
    assert resolve_lightning_precision("auto", device=torch.device("cpu")) == "32-true"


@pytest.mark.parametrize(
    ("native_bf16_supported", "expected_precision"),
    [
        (True, "bf16-mixed"),
        (False, "32-true"),
    ],
)
def test_resolve_lightning_precision_auto_cuda_requires_native_bf16(
    monkeypatch: pytest.MonkeyPatch,
    native_bf16_supported: bool,
    expected_precision: str,
) -> None:
    including_emulation_values = []

    def fake_is_bf16_supported(including_emulation: bool = True) -> bool:
        including_emulation_values.append(including_emulation)
        return native_bf16_supported

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_is_bf16_supported)

    assert resolve_lightning_precision("auto", device=torch.device("cuda")) == expected_precision
    assert including_emulation_values == [False]


def test_resolve_lightning_precision_device_string_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)

    assert resolve_lightning_precision("auto", device="cuda:0") == "bf16-mixed"
    assert resolve_lightning_precision("auto", device=torch.device("mps")) == "32-true"
    assert resolve_lightning_precision("auto", device="cpu") == "32-true"


def test_resolve_lightning_precision_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Invalid precision policy"):
        resolve_lightning_precision("16-mixed", device=torch.device("cpu"))


@pytest.mark.parametrize("model_dtype", ["bfloat16", "float16"])
def test_validate_precision_configuration_rejects_low_precision_full_finetune(model_dtype: str) -> None:
    with pytest.raises(ValueError) as exception_info:
        validate_precision_configuration(
            full_finetuning=True,
            model_dtype=model_dtype,
            allow_low_precision_full_finetune=False,
        )

    message = str(exception_info.value)
    assert "PyTorch AdamW" in message
    assert "no fp32 master copy" in message
    assert "round away" in message
    assert "autocast" in message
    assert "LoRA" in message
    assert "QLoRA" in message


@pytest.mark.parametrize(
    ("full_finetuning", "model_dtype", "allow_low_precision_full_finetune"),
    [
        (True, "auto", False),
        (True, "float32", False),
        (True, "bfloat16", True),
        (False, "bfloat16", False),
        (False, "float16", False),
    ],
)
def test_validate_precision_configuration_accepts_valid_combinations(
    full_finetuning: bool,
    model_dtype: str,
    allow_low_precision_full_finetune: bool,
) -> None:
    validate_precision_configuration(
        full_finetuning=full_finetuning,
        model_dtype=model_dtype,
        allow_low_precision_full_finetune=allow_low_precision_full_finetune,
    )


class MixedDtypeProbe(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trainable_bf16 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        self.trainable_fp32 = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.frozen_bf16 = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)


def test_inspect_trainable_dtypes_counts_only_trainable_parameters() -> None:
    report = inspect_trainable_dtypes(MixedDtypeProbe())

    assert report.total_parameters == 5
    assert report.low_precision_parameters == 2
    assert report.dtypes == {torch.bfloat16: 2, torch.float32: 3}


def test_inspect_trainable_dtypes_fp32_is_clean() -> None:
    report = inspect_trainable_dtypes(torch.nn.Linear(2, 2))

    assert report.total_parameters == 6
    assert report.low_precision_parameters == 0
    assert report.dtypes == {torch.float32: 6}


def test_inspect_trainable_dtypes_counts_float16_as_low_precision() -> None:
    report = inspect_trainable_dtypes(torch.nn.Linear(2, 2).to(torch.float16))

    assert report.total_parameters == 6
    assert report.low_precision_parameters == 6
    assert report.dtypes == {torch.float16: 6}


def test_inspect_trainable_dtypes_ignores_frozen_bfloat16_parameters() -> None:
    model = torch.nn.Linear(2, 2).to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    report = inspect_trainable_dtypes(model)

    assert report.total_parameters == 0
    assert report.low_precision_parameters == 0
    assert report.dtypes == {}


def test_validate_trainable_dtypes_raises_for_low_precision_full_finetune() -> None:
    model = torch.nn.Linear(2, 2).to(torch.bfloat16)

    with pytest.raises(RuntimeError, match="no fp32 master copy"):
        validate_trainable_dtypes(model, full_finetuning=True, allow_low_precision_full_finetune=False)


def test_validate_trainable_dtypes_warns_for_adapter_low_precision(caplog: pytest.LogCaptureFixture) -> None:
    model = torch.nn.Linear(2, 2).to(torch.bfloat16)

    with caplog.at_level(logging.WARNING, logger="maestro"):
        report = validate_trainable_dtypes(model, full_finetuning=False, allow_low_precision_full_finetune=False)

    assert report.low_precision_parameters == 6
    assert "Detected 6 trainable fp16/bf16 parameter values" in caplog.text


def _run_single_weight_adamw(dtype: torch.dtype, initial_value: float, steps: int = 10) -> torch.nn.Linear:
    layer = torch.nn.Linear(1, 1, bias=False).to(dtype)
    with torch.no_grad():
        layer.weight.fill_(initial_value)

    optimizer = AdamW(layer.parameters(), lr=2e-4)
    inputs = torch.ones((1, 1), dtype=dtype)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = layer(inputs).sum()
        loss.backward()
        optimizer.step()

    return layer


def test_adamw_erases_small_updates_in_bfloat16_numerical_characterization() -> None:
    """Characterize the silent-update-erasure bug fixed by fp32 full fine-tuning storage."""
    bf16_layer = _run_single_weight_adamw(torch.bfloat16, initial_value=0.139648)
    bf16_after = bf16_layer.weight.detach().cpu().clone()
    bf16_initial = torch.tensor([[0.139648]], dtype=torch.bfloat16)

    assert torch.equal(bf16_after, bf16_initial)

    fp32_initial_value = bf16_initial.float().item()
    fp32_layer = _run_single_weight_adamw(torch.float32, initial_value=fp32_initial_value)
    fp32_after = fp32_layer.weight.detach().cpu().clone()

    assert not torch.equal(fp32_after, torch.tensor([[fp32_initial_value]], dtype=torch.float32))
    assert fp32_after.item() == pytest.approx(0.137646, abs=2e-6)
