# SenseNova-U1.5-8B-MoT · TailSteer

<div style="display: flex; align-items: center; gap: 8px; max-width: 100%;">
  <a href="https://huggingface.co/spaces/hugging-apps/tailsteer-sensenova-u15-mot" title="Community demo by hugging-apps (Poli)" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/live-demo-compact.svg">
      <img src="https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/live-demo.svg" alt="Try the live demo — open in browser" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
  <a href="https://lyricccco.github.io/tailsteer/" title="TailSteer project page" style="display: block; min-width: 0;">
    <picture style="display: block; margin: 0;">
      <source media="(max-width: 590px), (min-width: 768px) and (max-width: 1151px)" srcset="https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/project-page-compact.svg">
      <img src="https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/project-page.svg" alt="TailSteer project page" style="display: block; width: auto; max-width: 100%; height: auto; margin: 0;">
    </picture>
  </a>
</div>

A drop-in [SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) checkpoint that reduces drift across successive edits while retaining text-to-image generation and single-turn editing.

## TailSteer model family

[FLUX.2 \[klein\] Base 9B](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer) · [SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer) · [Qwen-Image-2.1](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer)

[Watching TailSteer on GitHub](https://github.com/Lyricccco/tailsteer) lets you follow new model releases.

## Improved multi-turn with multi-inputs creative workflows

**A pottery workshop** · 10 turns

![Two potters pass a blue crane bowl and rearrange lemons and a banding wheel over ten edits. Base model on the left and TailSteer on the right.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/pottery-workshop.gif)

*At turn 10, grain covers the potters’ faces and the wall in the base image. Both faces and the pottery on the shelf remain clear after TailSteer.*

**A rangefinder camera** · 10 turns

![A rangefinder camera is restyled over ten edits. The lens cap and flash are attached and removed, and the camera is placed on a folded map. Base model on the left and TailSteer on the right.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/rangefinder-camera.gif)

[Step through the workflows and prompts](https://lyricccco.github.io/tailsteer/?model=sensenova#results-workflows) · [More single- and multi-input edits](https://lyricccco.github.io/tailsteer/?model=sensenova#results-visuals)

## Add & Preserve Bench

Each turn adds one object inside a fixed box. The curves measure preservation outside that box across 97 matched ten-turn sequences. At turn 10, TailSteer raises PSNR from 11.22 to **18.20 dB**.

![Ten-turn PSNR, SSIM and LPIPS curves for the base model, TailSteer and GPT-Image-2.5 Sunburst. TailSteer improves all three over the base at turn ten.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/add-and-preserve.png)

**Turn 10 · A church against a blue sky** — Add a small yellow bowl inside the box.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small yellow bowl.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/add-and-preserve-turn-10.png)

[Explore the scores and examples](https://lyricccco.github.io/tailsteer/?model=sensenova#results-preservation)

## Same text-to-image generation ability

Matching positions use the same prompt, seed and sampling schedule. Across all eleven pairs, TailSteer largely retains the base model’s composition, color and style.

![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a mechanical bird, a blue ice passage, an astronomer and a pomegranate.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/text-to-image.png)

[Inspect full-resolution pairs and original prompts](https://lyricccco.github.io/tailsteer/?model=sensenova#results-generation)

## Same single-turn image editing ability

A global edit and a local edit from [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench). In the bottom row, gray marks the excluded edit region. Brighter colors elsewhere mean a larger pixel error against the source.

![A field is rendered in ink wash. In a second image, a laptop casing is changed to bamboo fiber composite. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 30.36 to 35.73 dB.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/fb6c29908a1a205a91b9333f842b465a2211f355/media/single-turn-editing.png)

[Explore more global and local edits](https://lyricccco.github.io/tailsteer/?model=sensenova#results-single-turn)

## Use the checkpoint

In the [SenseNova-U1 inference checkout](https://github.com/OpenSenseNova/SenseNova-U1), set `--model_path` to the TailSteer ID or the directory containing the [downloaded checkpoint](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/tree/main).

```bash
python examples/editing/inference.py \
  --model_path sensenova/SenseNova-U1.5-8B-MoT-TailSteer \
  --image input.png --prompt "Change the jacket to blue." --output output.png
```

For a direct comparison, keep your sampler, inputs and seed fixed. On the next turn, feed each model its own previous output.

[Why drift accumulates](https://lyricccco.github.io/tailsteer/#motivation) · [How TailSteer works](https://lyricccco.github.io/tailsteer/#training) · [Training guide for a new backbone](https://lyricccco.github.io/tailsteer/#practice)

Weights are distributed under [Apache 2.0](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/blob/main/LICENSE). [Model notice](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/blob/main/NOTICE).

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
