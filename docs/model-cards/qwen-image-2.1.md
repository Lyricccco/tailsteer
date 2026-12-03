# Qwen-Image-2.1 · TailSteer

<div style="display: flex; align-items: center; gap: 8px; max-width: 100%;">
  <a href="https://huggingface.co/spaces/akhaliq/endless-edit-tailsteer" title="Community demo by akhaliq" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/live-demo-compact.svg">
      <img src="https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/live-demo.svg" alt="Try the live demo — open in browser" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
  <a href="https://lyricccco.github.io/tailsteer/" title="TailSteer project page" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/project-page-compact.svg">
      <img src="https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/project-page.svg" alt="TailSteer project page" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
</div>

A drop-in [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) checkpoint that reduces drift across successive edits while retaining text-to-image generation and single-turn editing.

## TailSteer model family

[FLUX.2 \[klein\] Base 9B](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer) · [SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer) · [Qwen-Image-2.1](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer)

[Watching TailSteer on GitHub](https://github.com/Lyricccco/tailsteer) lets you follow new model releases.

## Improved multi-turn with multi-inputs creative workflows

**Three leatherworkers** · 20 turns

![Three leatherworkers exchange clothes, gloves and a beret over twenty edits. The final edit returns the beret to the woman on the right. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/three-leatherworkers.gif)

*At turn 20, TailSteer returns the beret to the leatherworker on the right. The base model leaves it on the counter.*

**A seamstress at work** · 20 turns

![A seamstress uses a jade sewing machine, swaps spools, measures fabric and ties a finished sample over twenty edits. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/seamstress.gif)

[Step through the workflows and prompts](https://lyricccco.github.io/tailsteer/?model=qwen#results-workflows) · [More single- and multi-input edits](https://lyricccco.github.io/tailsteer/?model=qwen#results-visuals)

## Add & Preserve Bench

Each turn adds one object inside a fixed box. The curves measure preservation outside that box across 97 matched ten-turn sequences. At turn 10, TailSteer raises PSNR from 16.87 to **18.10 dB**.

![Ten-turn PSNR, SSIM and LPIPS curves for the base model, TailSteer and GPT-Image-2.5 Sunburst. TailSteer improves all three over the base at turn ten.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/add-and-preserve.png)

**Turn 10 · A woodland scene** — Add a small yellow daisy inside the box.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small yellow daisy.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/add-and-preserve-turn-10.png)

[Explore the scores and examples](https://lyricccco.github.io/tailsteer/?model=qwen#results-preservation)

## Same text-to-image generation ability

Matching positions use the same prompt, seed and sampling schedule. Across all eleven pairs, TailSteer largely retains the base model’s composition, color and style.

![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a rooftop courier, a flowing silk dress, a flower-covered tram and a repaired sneaker.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/text-to-image.png)

[Inspect full-resolution pairs and original prompts](https://lyricccco.github.io/tailsteer/?model=qwen#results-generation)

## Same single-turn image editing ability

A global edit and a local edit from [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench). In the bottom row, gray marks the excluded edit region. Brighter colors elsewhere mean a larger pixel error against the source.

![A portrait is reworked as a collage. In a second image, two people are asked to hug. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 13.73 to 14.31 dB.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/55dd50587a0cfce817a9f15a93bb2cd0ee6d8f90/media/single-turn-editing.png)

[Explore more global and local edits](https://lyricccco.github.io/tailsteer/?model=qwen#results-single-turn)

## Use the checkpoint

In your [Qwen-Image-2.1 Diffusers pipeline](https://huggingface.co/Qwen/Qwen-Image-2.1), replace the base model ID with the TailSteer ID or the directory containing the [downloaded checkpoint](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/tree/main).

```python
import torch
from diffusers import QwenImage21Pipeline

pipe = QwenImage21Pipeline.from_pretrained(
    "Lyricccco/Qwen-Image-2.1-TailSteer",
    torch_dtype=torch.bfloat16,
).to("cuda")
```

For a direct comparison, keep your sampler, inputs and seed fixed. On the next turn, feed each model its own previous output.

[Why drift accumulates](https://lyricccco.github.io/tailsteer/#motivation) · [How TailSteer works](https://lyricccco.github.io/tailsteer/#training) · [Training guide for a new backbone](https://lyricccco.github.io/tailsteer/#practice)

[ComfyUI setup](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/blob/main/comfyui/README.md) · [Qwen Research License](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/blob/main/LICENSE) · [Model notice](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/blob/main/NOTICE). Improved using Qwen.

## Citation

If you use TailSteer, please cite the [arXiv paper (v1)](https://arxiv.org/abs/2611.06741v1).

```bibtex
@misc{li2026tailsteer,
  title         = {{TailSteer}: Trajectory-Tail Steering for Drift-Resistant Multi-turn Image Editing},
  author        = {Ruikang Li and Zixuan Chen and Jiarui Wu and Mingde Yao and
                   Yiyuan Zhang and Yujin Wang and Hanming Deng and Lewei Lu and Tianfan Xue},
  year          = {2026},
  eprint        = {2611.06741v1},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.06741v1}
}
```
