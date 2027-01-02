import csv
from types import SimpleNamespace

import lightning
import pytest
import torch
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, TensorDataset

from maestro.trainer.common.weight_motion import WeightMotionMonitor
from maestro.trainer.models.florence_2.core import Florence2Configuration
from maestro.trainer.models.paligemma_2.core import PaliGemma2Configuration
from maestro.trainer.models.qwen_2_5_vl.core import Qwen25VLConfiguration


class SingleWeightModule(lightning.LightningModule):
    def __init__(self, dtype):
        super().__init__()
        self.input_dtype = dtype
        self.linear = torch.nn.Linear(1, 1, bias=False, dtype=dtype)
        with torch.no_grad():
            self.linear.weight.fill_(0.139648)

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        return (self.linear(inputs) - targets).pow(2).mean()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-5, weight_decay=0.0)

    def train_dataloader(self):
        inputs = torch.ones(8, 1, dtype=self.input_dtype)
        targets = torch.zeros(8, 1, dtype=self.input_dtype)
        return DataLoader(TensorDataset(inputs, targets), batch_size=1)


class LargeWeightModule(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(10_000_000))

    def training_step(self, batch, batch_idx):
        return self.weight.sum()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=0.0)

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=1)


class ZeroGradientModule(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))

    def training_step(self, batch, batch_idx):
        return self.weight.sum() * 0

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=0.0)

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=1)


class ManualTwoOptimizerModule(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.first_weight = torch.nn.Parameter(torch.tensor(1.0))
        self.second_weight = torch.nn.Parameter(torch.tensor(2.0))

    def training_step(self, batch, batch_idx):
        first_optimizer, second_optimizer = self.optimizers()
        first_optimizer.zero_grad()
        second_optimizer.zero_grad()
        loss = ((self.first_weight + self.second_weight) * batch[0]).pow(2).mean()
        self.manual_backward(loss)
        first_optimizer.step()
        second_optimizer.step()
        return loss

    def configure_optimizers(self):
        return [
            torch.optim.AdamW([self.first_weight], lr=1e-3, weight_decay=0.0),
            torch.optim.AdamW([self.second_weight], lr=1e-3, weight_decay=0.0),
        ]

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=1)


class MostlyZeroEmbeddingGradModule(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(100, 4)
        with torch.no_grad():
            self.embedding.weight.fill_(1.0)

    def training_step(self, batch, batch_idx):
        indices = batch[0]
        return self.embedding(indices).pow(2).mean()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=0.0)

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.zeros(8, dtype=torch.long)), batch_size=1)


def fit_module(module, monitor, max_steps, logger=False, **trainer_kwargs):
    trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=max_steps,
        callbacks=[monitor],
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **trainer_kwargs,
    )
    trainer.fit(module)


def fit_single_weight(dtype, monitor, max_steps=2):
    fit_module(SingleWeightModule(dtype), monitor, max_steps=max_steps)


@pytest.mark.parametrize(
    ("dtype", "expected_share"),
    [
        (torch.bfloat16, 0.0),
        (torch.float32, 1.0),
    ],
)
def test_cpu_weight_motion_detects_bf16_rounding_and_fp32_motion(dtype, expected_share):
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_single_weight(dtype=dtype, monitor=monitor)

    assert monitor.last_report is not None
    assert monitor.last_report["checked"] == 1
    assert monitor.last_report["share"] == expected_share


def test_optimizer_hooks_cover_every_step_including_final_step():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_single_weight(dtype=torch.float32, monitor=monitor, max_steps=3)

    assert monitor.probe_count == 3
    assert monitor.last_report is not None
    assert monitor.last_report["optimizer_step"] == 3


def test_fit_restart_does_not_duplicate_hooks_and_teardown_removes_them():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    trainer = SimpleNamespace(optimizers=[optimizer], logger=None)
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    monitor.on_fit_start(trainer=trainer, pl_module=object())
    monitor.on_fit_start(trainer=trainer, pl_module=object())

    assert len(optimizer._optimizer_step_pre_hooks) == 1
    assert len(optimizer._optimizer_step_post_hooks) == 1

    monitor.teardown(trainer=trainer, pl_module=object())

    assert len(optimizer._optimizer_step_pre_hooks) == 0
    assert len(optimizer._optimizer_step_post_hooks) == 0


def test_probe_metrics_are_written_to_trainer_logger(tmp_path):
    experiment_logger = CSVLogger(save_dir=tmp_path, name="weight-motion")
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_module(SingleWeightModule(torch.float32), monitor, max_steps=1, logger=experiment_logger)

    with open(experiment_logger.experiment.metrics_file_path) as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    assert len(rows) == 1
    assert rows[0]["step"] == "1"
    assert rows[0]["weight_motion/share"] == "1.0"
    assert rows[0]["weight_motion/nonzero_grad_share"] == "1.0"
    assert rows[0]["weight_motion/checked"] == "1"


def test_optimizer_step_without_closure_captures_already_computed_gradient():
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3, weight_decay=0.0)
    trainer = SimpleNamespace(optimizers=[optimizer], logger=None)
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)
    monitor.on_fit_start(trainer=trainer, pl_module=object())

    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert monitor.probe_count == 1
    assert monitor.last_report is not None
    assert monitor.last_report["checked"] == 4
    assert monitor.last_report["share"] == 1.0

    monitor.teardown(trainer=trainer, pl_module=object())


def test_multiple_optimizers_have_independent_step_counts_and_reports():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_module(ManualTwoOptimizerModule(), monitor, max_steps=2)

    assert monitor.probe_count == 2
    assert set(monitor.last_reports) == {0, 1}
    assert monitor.last_reports[0]["optimizer_step"] == 1
    assert monitor.last_reports[1]["optimizer_step"] == 1
    assert monitor.last_reports[0]["share"] == 1.0
    assert monitor.last_reports[1]["share"] == 1.0


def test_gradient_accumulation_probes_only_completed_optimizer_steps():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_module(SingleWeightModule(torch.float32), monitor, max_steps=2, accumulate_grad_batches=2)

    assert monitor.probe_count == 2
    assert monitor.last_report is not None
    assert monitor.last_report["optimizer_step"] == 2
    assert monitor.last_report["checked"] == 1
    assert monitor.last_report["share"] == 1.0


def test_float_motion_comparison_treats_unchanged_nan_storage_as_unmoved():
    from maestro.trainer.common.weight_motion import _storage_values_differ

    before = torch.tensor([float("nan")], dtype=torch.float32)
    after = before.clone()

    assert not _storage_values_differ(before=before, after=after).item()


def test_sampling_does_not_consume_global_training_rng():
    monitor = WeightMotionMonitor(max_samples_per_tensor=64)
    parameter = torch.zeros(10_000)

    torch.manual_seed(123)
    expected_next_value = torch.rand(1)

    torch.manual_seed(123)
    monitor._sample_candidate_indices(parameter)
    actual_next_value = torch.rand(1)

    assert torch.equal(actual_next_value, expected_next_value)


def test_large_tensor_probe_is_memory_bounded():
    monitor = SnapshotSizingMonitor(every_n_optimizer_steps=1, max_samples_per_tensor=64)

    fit_module(LargeWeightModule(), monitor, max_steps=1)

    assert monitor.last_report is not None
    assert len(monitor.last_report["tensors"]) == 1
    tensor_report = monitor.last_report["tensors"][0]
    assert tensor_report["numel"] == 10_000_000
    assert 0 < tensor_report["sampled_candidates"] <= 64
    assert 0 < tensor_report["checked"] <= 64
    assert tensor_report["checked"] == tensor_report["sampled_candidates"]
    assert monitor.last_report["sampled_candidates"] <= 64

    assert 0 < monitor.captured_before_max_numel <= 64


class SnapshotSizingMonitor(WeightMotionMonitor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.captured_before_max_numel = 0

    def _capture_optimizer_parameters(self, optimizer):
        super()._capture_optimizer_parameters(optimizer)
        for captures in self._pending_captures.values():
            for entry in captures:
                self.captured_before_max_numel = max(self.captured_before_max_numel, entry["before"].numel())
                self.captured_before_max_numel = max(self.captured_before_max_numel, entry["indices"].numel())


def test_zero_gradient_probe_reports_zero_checked_without_indexing_failure():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_module(ZeroGradientModule(), monitor, max_steps=1)

    assert monitor.last_report is not None
    assert monitor.last_report["checked"] == 0
    assert monitor.last_report["nonzero_gradients"] == 0
    assert monitor.last_report["nonzero_grad_share"] == 0.0


def test_mostly_zero_embedding_gradient_exposes_sparse_sampling_without_crashing():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1)

    fit_module(MostlyZeroEmbeddingGradModule(), monitor, max_steps=1)

    assert monitor.last_report is not None
    assert monitor.last_report["sampled_candidates"] == 400
    assert monitor.last_report["checked"] == 4
    assert 0.0 < monitor.last_report["nonzero_grad_share"] < 1.0
    assert monitor.last_report["share"] == 1.0


@pytest.mark.parametrize(
    "configuration_class",
    [
        Florence2Configuration,
        PaliGemma2Configuration,
        Qwen25VLConfiguration,
    ],
)
def test_weight_motion_monitor_is_opt_in_for_recipe_configurations(configuration_class):
    default_config = configuration_class(dataset="unused", device="cpu")
    explicit_config = configuration_class(dataset="unused", device="cpu", weight_motion_interval=17)

    assert default_config.weight_motion_interval == 0
    assert explicit_config.weight_motion_interval == 17


def test_strict_mode_raises_when_low_precision_weights_do_not_move():
    monitor = WeightMotionMonitor(every_n_optimizer_steps=1, strict=True)

    with pytest.raises(RuntimeError, match="small updates can round away"):
        fit_single_weight(dtype=torch.bfloat16, monitor=monitor, max_steps=1)

    assert monitor.probe_count == 1


@pytest.mark.parametrize(
    ("constructor_kwargs", "expected_error"),
    [
        ({"every_n_optimizer_steps": 0}, ValueError),
        ({"max_samples_per_tensor": 0}, ValueError),
        ({"min_moved_share": -0.1}, ValueError),
        ({"min_moved_share": 1.1}, ValueError),
        ({"every_n_optimizer_steps": 1.5}, TypeError),
    ],
)
def test_constructor_validates_ranges(constructor_kwargs, expected_error):
    with pytest.raises(expected_error):
        WeightMotionMonitor(**constructor_kwargs)
