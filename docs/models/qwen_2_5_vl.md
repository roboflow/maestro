---
comments: true
---

## Overview

Qwen2.5-VL is a cutting-edge vision-language model that integrates powerful visual understanding and advanced language processing in a unified framework. It excels across a range of tasks—from extensive image recognition and precise object grounding to sophisticated text extraction, document parsing, and dynamic video comprehension—making it ideal for both desktop and mobile applications.

Building on significant improvements over its predecessor, Qwen2-VL, the Qwen2.5-VL series (including the high-performing 7B-Instruct and the edge-optimized 3B variants) sets new standards by outperforming models like GPT-4o-mini in various tasks.

## Install

```bash
pip install "maestro[qwen_2_5_vl]"
pip install "git+https://github.com/huggingface/transformers"
```

!!! warning
    Support for Qwen2.5-VL in transformers is experimental.
    Please install transformers from source to ensure compatibility.

## Train

The training routines support various optimization strategies such as LoRA, QLoRA, and freezing the vision encoder. Customize your fine-tuning process via CLI or Python to align with your dataset and task requirements.

### CLI

Kick off training from the command line by running the command below. Be sure to replace the dataset path and adjust the hyperparameters (such as epochs and batch size) to suit your needs.

```bash
maestro qwen_2_5_vl train \
  --dataset "dataset/location" \
  --epochs 10 \
  --batch-size 4 \
  --optimization_strategy "qlora" \
  --metrics "edit_distance"
```

### Python

For more control, you can fine-tune Qwen2.5-VL using the Python API. Create a configuration dictionary with your training parameters and pass it to the train function to integrate the process into your custom workflow.

```python
from maestro.trainer.models.qwen_2_5_vl.core import train

config = {
    "dataset": "dataset/location",
    "epochs": 10,
    "batch_size": 4,
    "optimization_strategy": "qlora",
    "metrics": ["edit_distance"],
}

train(config)
```

## Precision and full fine-tuning

For full fine-tuning (`optimization_strategy="none"`), the default `model_dtype="auto"` now loads trainable weights in fp32. LoRA and QLoRA behavior is unchanged: `auto` still loads the frozen base model in bf16, while PEFT trainable adapter weights are fp32. Separately, `precision="auto"` selects Lightning `bf16-mixed` only on CUDA devices with native hardware bf16 support; it selects `32-true` on CPU, MPS, and CUDA devices without native bf16. Explicit `precision` and `model_dtype` values are passed through as requested. The precision policy applies to every optimization strategy, so on CUDA devices with native bf16 support, LoRA and QLoRA compute also runs under `bf16-mixed` autocast. This affects compute only: parameters, gradients, and optimizer states keep their dtypes, and autocast never rounds stored weights.

The fp32 default avoids silent loss of optimizer updates. PyTorch AdamW updates parameters in place and does not keep an fp32 master copy. If the authoritative weight is bf16, a small update can be rounded back to the original value when written to memory. For example, a bf16 weight initialized at `0.139648` remains bit-identical after ten AdamW steps at `lr=2e-4` in a minimal single-weight linear layer, while the same fp32 weight moves to approximately `0.137646`. With fp32 authoritative weights, `bf16-mixed` autocast still performs bf16 compute where CUDA supports it, but the optimizer updates the fp32 weights.

### Parameter-state memory estimates

The table below uses the 3,754,622,976 parameters listed in the public [Qwen2.5-VL-3B-Instruct safetensors metadata](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). These are analytical parameter-side estimates only. They exclude activations, temporary autocast casts, CUDA memory fragmentation, vision-input size, gradient-checkpointing choices, and other runtime overhead.

| Full fine-tuning layout | Weight bytes/param | Gradient bytes/param | AdamW first moment | AdamW second moment | Total bytes/param | Approximate total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy bf16 weights, no fp32 master copy | 2 | 2 | 2 | 2 | 8 | 27.97 GiB |
| fp32 authoritative weights (including fp32 with bf16 autocast) | 4 | 4 | 4 | 4 | 16 | 55.95 GiB |

In the bf16 legacy layout, PyTorch allocates AdamW state with the same low-precision dtype as the bf16 parameters. In the fp32 layout, weights, gradients, and both AdamW moments are fp32. Mixed-precision autocast does not mean the authoritative weights are bf16: it casts eligible compute operations to bf16 while leaving the fp32 parameters authoritative for the update.

If memory is constrained, use LoRA or QLoRA rather than low-precision full fine-tuning. The previous behavior remains available only as an explicit legacy opt-in:

```bash
maestro qwen_2_5_vl train \
  --dataset "dataset/location" \
  --optimization_strategy "none" \
  --model_dtype "bfloat16" \
  --allow_low_precision_full_finetune
```

Further reading:

- [Micikevicius et al., Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- [Kalamkar et al., A Study of BFLOAT16 for Deep Learning](https://arxiv.org/abs/1905.12322)
- [Hugging Face mixed precision training documentation](https://huggingface.co/docs/transformers/mixed_precision_training)

## Load

Load a pre-trained or fine-tuned Qwen2.5-VL model along with its processor using the load_model function. Specify your model's path and the desired optimization strategy.

```python
from maestro.trainer.models.qwen_2_5_vl.checkpoints import (
    OptimizationStrategy, load_model
)

processor, model = load_model(
    model_id_or_path="model/location",
    optimization_strategy=OptimizationStrategy.NONE
)
```

## Predict

Perform inference with Qwen2.5-VL using the predict function. Supply an image and a text prefix to obtain predictions, such as object detection outputs or captions.

```python
from maestro.trainer.common.datasets.jsonl import JSONLDataset
from maestro.trainer.models.qwen_2_5_vl.inference import predict

ds = JSONLDataset(
    jsonl_file_path="dataset/location/test/annotations.jsonl",
    image_directory_path="dataset/location/test",
)

image, entry = ds[0]

predict(model=model, processor=processor, image=image, prefix=entry["prefix"])
```
