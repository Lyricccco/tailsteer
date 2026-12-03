# FLUX.2 [klein] Base 9B · TailSteer

<div style="display: flex; align-items: center; gap: 8px; max-width: 100%;">
  <a href="https://huggingface.co/spaces/hugging-apps/flux2-klein-tailsteer" title="Community demo by hugging-apps (Poli)" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/live-demo-compact.svg">
      <img src="https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/live-demo.svg" alt="Try the live demo — open in browser" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
  <a href="https://lyricccco.github.io/tailsteer/" title="TailSteer project page" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/project-page-compact.svg">
      <img src="https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/project-page.svg" alt="TailSteer project page" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
</div>

A drop-in [FLUX.2 \[klein\] Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) checkpoint that reduces drift across successive edits while retaining text-to-image generation and single-turn editing.

## TailSteer model family

[FLUX.2 \[klein\] Base 9B](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer) · [SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer) · [Qwen-Image-2.1](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer)

[Watching TailSteer on GitHub](https://github.com/Lyricccco/tailsteer) lets you follow new model releases.

## Improved multi-turn with multi-inputs creative workflows

**A bowl at the café** · 10 turns

![The two café owners stage a cobalt crane bowl, lemons, a carafe and a mug over ten edits. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/cafe-bowl.gif)

**At the mountain station** · 10 turns

![A traveler and her collie sit at a mountain station as a trail map, compass, books and flowers are arranged around their satchel over ten turns. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/mountain-station.gif)

*At turn 10, compare the traveler’s face and the wooden wall behind her. Both have picked up texture and a stronger orange cast in the base image.*

[Step through the workflows and prompts](https://lyricccco.github.io/tailsteer/?model=flux2#results-workflows) · [More single- and multi-input edits](https://lyricccco.github.io/tailsteer/?model=flux2#results-visuals)

## Add & Preserve Bench

Each turn adds one object inside a fixed box. The curves measure preservation outside that box across 97 matched ten-turn sequences. At turn 10, TailSteer raises PSNR from 13.78 to **19.91 dB**.

![Ten-turn PSNR, SSIM and LPIPS curves for the base model, TailSteer and GPT-Image-2.5 Sunburst. TailSteer improves all three over the base at turn ten.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/add-and-preserve.png)

**Turn 10 · A concert stage** — Add a small green button inside the box.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small green button.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/add-and-preserve-turn-10.png)

[Explore the scores and examples](https://lyricccco.github.io/tailsteer/?model=flux2#results-preservation)

## Same text-to-image generation ability

Matching positions use the same prompt, seed and sampling schedule. Across all eleven pairs, TailSteer largely retains the base model’s composition, color and style.

![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a sailmaker, a glass wave, a flying koi and a white horse.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/text-to-image.png)

[Inspect full-resolution pairs and original prompts](https://lyricccco.github.io/tailsteer/?model=flux2#results-generation)

## Same single-turn image editing ability

A global edit and a local edit from [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench). In the bottom row, gray marks the excluded edit region. Brighter colors elsewhere mean a larger pixel error against the source.

![A dog portrait becomes graffiti art. In a second image, a guitar is added to a girl’s hands and her arms are repositioned. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 30.24 to 37.76 dB.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/62a1c83cec7be7e5f74220c60dee124ae8f2a79e/media/single-turn-editing.png)

[Explore more global and local edits](https://lyricccco.github.io/tailsteer/?model=flux2#results-single-turn)

## Use the checkpoint

In your [FLUX.2 Diffusers pipeline](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), replace the base model ID with the TailSteer ID or the directory containing the [downloaded checkpoint](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/tree/main).

```python
import torch
from diffusers import Flux2KleinPipeline

pipe = Flux2KleinPipeline.from_pretrained(
    "Lyricccco/FLUX.2-klein-base-9B-TailSteer",
    torch_dtype=torch.bfloat16,
).to("cuda")
```

For a direct comparison, keep your sampler, inputs and seed fixed. On the next turn, feed each model its own previous output.

[Why drift accumulates](https://lyricccco.github.io/tailsteer/#motivation) · [How TailSteer works](https://lyricccco.github.io/tailsteer/#training) · [Training guide for a new backbone](https://lyricccco.github.io/tailsteer/#practice)

Black Forest Labs licenses the FLUX weights under the [FLUX Non-Commercial License](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/blob/main/LICENSE.md). [Model notice](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/blob/main/NOTICE).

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
