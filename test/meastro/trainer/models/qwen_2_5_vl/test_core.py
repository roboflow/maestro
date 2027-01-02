from typing import ClassVar

import pytest
import torch

from maestro.trainer.models.qwen_2_5_vl import core
from maestro.trainer.models.qwen_2_5_vl.core import Qwen25VLConfiguration


def test_train_rejects_low_precision_full_finetune_before_model_load(monkeypatch) -> None:
    def fail_load_model(**kwargs):
        raise AssertionError("load_model must not be called for an invalid precision configuration")

    monkeypatch.setattr(core, "load_model", fail_load_model)
    config = Qwen25VLConfiguration(
        dataset="unused",
        device="cpu",
        optimization_strategy="none",
        model_dtype="bfloat16",
    )

    with pytest.raises(ValueError, match="no fp32 master copy"):
        core.train(config)


class FakeDataset:
    def __getitem__(self, index: int):
        return None, {"prefix": "prefix", "suffix": "suffix"}


class FakeLoader:
    def __init__(self) -> None:
        self.dataset = FakeDataset()


class FakeLightningTrainer:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.fit_module = None
        self.instances.append(self)

    def fit(self, pl_module) -> None:
        self.fit_module = pl_module


def test_train_wires_precision_policy_and_validates_before_loading(monkeypatch, tmp_path) -> None:
    events = []
    load_model_kwargs = {}
    original_validate_precision_configuration = core.validate_precision_configuration
    original_validate_trainable_dtypes = core.validate_trainable_dtypes

    def recorded_validate_precision_configuration(**kwargs) -> None:
        events.append("validate_precision_configuration")
        original_validate_precision_configuration(**kwargs)

    def fake_load_model(**kwargs):
        events.append("load_model")
        load_model_kwargs.update(kwargs)
        return object(), torch.nn.Linear(2, 2)

    def recorded_validate_trainable_dtypes(model, **kwargs):
        events.append("validate_trainable_dtypes")
        return original_validate_trainable_dtypes(model, **kwargs)

    def fake_trainer_module(**kwargs):
        return kwargs

    train_loader = FakeLoader()
    valid_loader = FakeLoader()
    test_loader = FakeLoader()

    monkeypatch.setattr(core, "validate_precision_configuration", recorded_validate_precision_configuration)
    monkeypatch.setattr(core, "validate_trainable_dtypes", recorded_validate_trainable_dtypes)
    monkeypatch.setattr(core, "load_model", fake_load_model)
    monkeypatch.setattr(core, "ensure_reproducibility", lambda **kwargs: None)
    monkeypatch.setattr(core, "create_new_run_directory", lambda base_output_dir: str(tmp_path / "run"))
    monkeypatch.setattr(core, "resolve_dataset_path", lambda dataset: tmp_path)
    monkeypatch.setattr(core, "create_data_loaders", lambda **kwargs: (train_loader, valid_loader, test_loader))
    monkeypatch.setattr(core, "Qwen25VLTrainer", fake_trainer_module)
    monkeypatch.setattr(core.lightning, "Trainer", FakeLightningTrainer)
    FakeLightningTrainer.instances = []

    config = Qwen25VLConfiguration(dataset="unused", device="cpu", optimization_strategy="none")
    core.train(config)

    assert events == ["validate_precision_configuration", "load_model", "validate_trainable_dtypes"]
    assert load_model_kwargs["model_dtype"] == "auto"
    assert len(FakeLightningTrainer.instances) == 1
    assert FakeLightningTrainer.instances[0].kwargs["precision"] == "32-true"
