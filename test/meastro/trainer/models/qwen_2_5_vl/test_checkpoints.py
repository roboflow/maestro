import pytest
import torch

from maestro.trainer.models.qwen_2_5_vl import checkpoints
from maestro.trainer.models.qwen_2_5_vl.checkpoints import OptimizationStrategy, load_model


class FakeTokenizer:
    padding_side = "right"


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.printed_trainable_parameters = False

    def to(self, *args, **kwargs):
        return self

    def print_trainable_parameters(self) -> None:
        self.printed_trainable_parameters = True


@pytest.fixture
def pretrained_mocks(monkeypatch: pytest.MonkeyPatch) -> dict:
    model_from_pretrained_kwargs = []
    processor_from_pretrained_kwargs = []

    def fake_model_from_pretrained(*args, **kwargs) -> FakeModel:
        model_from_pretrained_kwargs.append(kwargs)
        return FakeModel()

    def fake_processor_from_pretrained(*args, **kwargs) -> FakeProcessor:
        processor_from_pretrained_kwargs.append(kwargs)
        return FakeProcessor()

    monkeypatch.setattr(
        checkpoints.Qwen2_5_VLForConditionalGeneration,
        "from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        checkpoints.Qwen2_5_VLProcessor,
        "from_pretrained",
        fake_processor_from_pretrained,
    )
    monkeypatch.setattr(checkpoints, "get_peft_model", lambda model, lora_config: model)

    return {
        "model_kwargs": model_from_pretrained_kwargs,
        "processor_kwargs": processor_from_pretrained_kwargs,
    }


@pytest.mark.parametrize(
    ("optimization_strategy", "model_dtype", "expected_dtype"),
    [
        (OptimizationStrategy.NONE, "auto", torch.float32),
        (OptimizationStrategy.LORA, "auto", torch.bfloat16),
        (OptimizationStrategy.QLORA, "auto", torch.bfloat16),
        (OptimizationStrategy.LORA, "float32", torch.float32),
    ],
)
def test_load_model_resolves_model_dtype_without_network(
    pretrained_mocks: dict,
    optimization_strategy: OptimizationStrategy,
    model_dtype: str,
    expected_dtype: torch.dtype,
) -> None:
    processor, model = load_model(
        model_id_or_path="fake-model",
        revision="fake-revision",
        device="cpu",
        optimization_strategy=optimization_strategy,
        model_dtype=model_dtype,
    )

    assert len(pretrained_mocks["model_kwargs"]) == 1
    assert pretrained_mocks["model_kwargs"][0]["torch_dtype"] == expected_dtype
    assert processor.tokenizer.padding_side == "left"
    if optimization_strategy in {OptimizationStrategy.LORA, OptimizationStrategy.QLORA}:
        assert model.printed_trainable_parameters
