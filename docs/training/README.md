# Train TailSteer

This example trains FLUX.2 [klein] Base 9B with the paper configuration. Run it from the repository root with the FLUX.2 environment active. Caching and training use eight GPUs. The final comparison uses one. [Environment setup](../preparation.md#environment-and-upstream-code) · [Other backbones](../../README.md#choose-your-backbone)

## Cache

Download the frozen base model and the source images with their editing instructions. Run the base model on the single-edit requests to build its trajectory cache.

```bash
hf auth login
tailsteer prepare model --backbone flux2-klein-base-9b
tailsteer prepare training-source
tailsteer cache --backbone flux2-klein-base-9b --gpus 8
```

The source dataset contains 11,947 images and 47,788 independent requests. Each backbone builds its own cache. For FLUX.2, `cache/flux2-klein-base-9b/` holds sampled denoising states, final edits, and preservation masks. [Source dataset](https://huggingface.co/datasets/Lyricccco/TailSteer-Source) · [Use your own images and prompts](../preparation.md#tailsteer-source-data)

## Training

```bash
tailsteer train --backbone flux2-klein-base-9b --gpus 8
```

The trainable model starts from cached states and takes its own denoising steps. Early predictions match the frozen model. Near the tail, the target keeps the base model’s edit and restores the source in the region to preserve.

The paper run takes 2,000 updates and writes inference weights to `runs/flux2-klein-base-9b/exports/step-00002000/`. To resume an interrupted run, add `--resume auto` to the same training command. [FLUX.2 configuration](../../configs/train/flux2-klein-base-9b.yaml) · [Checkpoint and resume details](../training.md#checkpoints-and-continuation)

For a new backbone, start with a small peak learning rate and increase it while checking both the requested edit and the surrounding region. The released runs use `1e-5` for FLUX.2 and SenseNova and `1e-6` for Qwen. [Per-backbone settings](../training.md#paper-defaults)

## Inference

Compare the trained checkpoint with the base model on the 20-turn café demo. Each model edits its own previous output.

```bash
tailsteer infer --run-dir runs/flux2-klein-base-9b --step 2000 \
  --inference-suite cafe-20turn --gpus 1 --output-dir outputs/trained
```

Open `outputs/trained/cafe-20turn/tasks/0001-01/comparison/` for the side-by-side images. [Other inference suites](../inference.md#included-demos) · [Add & Preserve evaluation](../evaluation.md#add--preserve)
