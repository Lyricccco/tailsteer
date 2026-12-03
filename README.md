<div align="center">
<img src="website/assets/mark.svg" width="56" alt="TailSteer trajectory mark">

# TailSteer

[![Retain the base models' original generative and editing capabilities. Unlock long-horizon preservation that rivals—or even surpasses—GPT-Image-2.5 Sunburst.](website/assets/readme/slogan.svg)](https://lyricccco.github.io/tailsteer/)

<p align="center">
  <a href="https://arxiv.org/abs/2611.06741v1"><img src="https://img.shields.io/badge/arXiv-2611.06741-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=26323F" alt="arXiv · 2611.06741" align="middle"></a>
  <a href="https://lyricccco.github.io/tailsteer/"><img src="docs/badges/project-page.svg" alt="Project page · Method &amp; results ↗" align="middle"></a>
</p>

**Download TailSteer models** · [Run locally ↓](#quick-start)

[![FLUX.2 [klein] Base 9B · TailSteer](https://img.shields.io/badge/FLUX.2_%5Bklein%5D_Base_9B-TailSteer-692568?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer)
[![SenseNova-U1.5-8B-MoT · TailSteer](https://img.shields.io/badge/SenseNova--U1.5--8B--MoT-TailSteer-692568?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer)
[![Qwen-Image-2.1 · TailSteer](https://img.shields.io/badge/Qwen--Image--2.1-TailSteer-692568?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer)

**Try community demos online** · No setup ↓

[![By akhaliq — Qwen-Image-2.1 TailSteer](https://img.shields.io/badge/By_akhaliq-Qwen--Image--2.1_TailSteer-692568?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/spaces/akhaliq/endless-edit-tailsteer)<br>
[![By hugging-apps (Poli) — FLUX.2 TailSteer](https://img.shields.io/badge/By_hugging--apps_%28Poli%29-FLUX.2_TailSteer-692568?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/spaces/hugging-apps/flux2-klein-tailsteer)
[![By hugging-apps (Poli) — SenseNova-U1.5-8B-MoT TailSteer](https://img.shields.io/badge/By_hugging--apps_%28Poli%29-SenseNova_TailSteer-692568?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/spaces/hugging-apps/tailsteer-sensenova-u15-mot)

[![Hugging Face dataset · Source data](https://img.shields.io/badge/Dataset-Source_data-345D91?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/datasets/Lyricccco/TailSteer-Source)
[![Hugging Face dataset · Add & Preserve Bench](https://img.shields.io/badge/Dataset-Add_%26_Preserve_Bench-345D91?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/datasets/Lyricccco/Add-and-Preserve)
[![Hugging Face dataset · Original images](https://img.shields.io/badge/Dataset-Original_images-345D91?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=26323F)](https://huggingface.co/datasets/Lyricccco/TailSteer-Results/tree/main/originals)

</div>

TailSteer is a final training stage after SFT, RL or OPD. It reduces the visual drift that accumulates as each edited image becomes the next input, while largely retaining the base model’s text-to-image and single-turn editing capabilities. The released checkpoints run in the original inference pipeline.

![Twenty skeleton-guided Ryze dance edits with FLUX.2](website/assets/readme/flux2/multi-input.gif)

*Twenty skeleton-guided dance edits on FLUX.2 [klein] Base 9B. Each branch reuses its own previous output. TailSteer follows the changing pose while reducing cumulative drift.* [→&nbsp;More&nbsp;workflow&nbsp;GIFs](#improved-multi-turn-with-multi-inputs-creative-workflows)

## Try TailSteer

<p align="center">
  <a href="#choose-your-backbone"><img src="docs/figures/checkpoint-swap.svg" alt="Load the TailSteer checkpoint in place of the base checkpoint. The image, prompt, and official inference pipeline stay the same."></a><br>
  <a href="#choose-your-backbone">Choose your backbone →</a>
</p>

### Quick start

Run the 20-turn café demo with FLUX.2 [klein] Base 9B on one GPU. Start in a terminal with Python 3.10.

```bash
git clone --depth 1 https://github.com/Lyricccco/tailsteer.git
cd tailsteer

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML
python scripts/setup.py flux2-klein-base-9b
hf auth login

tailsteer infer --backbone flux2-klein-base-9b \
  --checkpoint Lyricccco/FLUX.2-klein-base-9B-TailSteer \
  --policies tailsteer --inference-suite cafe-20turn --gpus 1
```

The 20 edited frames are saved in `outputs/flux2-klein-base-9b/cafe-20turn/tasks/0001-01/tailsteer/`.

**Compare with the base model.** Download its weights and run the same demo with the default policies. The base model and TailSteer each edit their own previous output.

```bash
tailsteer prepare model --backbone flux2-klein-base-9b
tailsteer infer --backbone flux2-klein-base-9b \
  --checkpoint Lyricccco/FLUX.2-klein-base-9B-TailSteer \
  --inference-suite cafe-20turn --gpus 1 --output-dir outputs/compare
```

Open `outputs/compare/cafe-20turn/tasks/0001-01/comparison/` for a side-by-side PNG of each turn.

### Choose your backbone

Use the identifier in the middle column for both `scripts/setup.py` and `--backbone`. The `--checkpoint` argument accepts a Hub model ID, a local checkpoint directory or an inference export from training.

| Backbone | `--backbone` and paper training config | Complete TailSteer weights |
| --- | --- | --- |
| FLUX.1 Kontext dev | [`flux1-kontext-dev`](configs/train/flux1-kontext-dev.yaml) | Train with the supplied configuration |
| FLUX.2 [klein] Base 9B | [`flux2-klein-base-9b`](configs/train/flux2-klein-base-9b.yaml) | [Download](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer) |
| Qwen-Image-2.1 | [`qwen-image-2.1`](configs/train/qwen-image-2.1.yaml) | [Download](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer) |
| SenseNova-U1.5-8B-MoT | [`sensenova-u1.5-8b-mot`](configs/train/sensenova-u1.5-8b-mot.yaml) | [Download](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer) |

Use a separate environment for Qwen’s dependencies. Checkpoint access follows each model’s Hub permissions and license. [Environment and model preparation](docs/preparation.md) · [Qwen ComfyUI workflows](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/blob/main/comfyui/README.md)

The four bundled demos cover a 20-turn café scene, skeleton-guided dance, object composition and people composition. Use `--inference-suite demos` to run every demo supported by your backbone. [Demo inputs, prompts and reference results](demo-testset) · [Inference guide and custom inputs](docs/inference.md)

## Train TailSteer

TailSteer’s **data-free training** builds targets from source images and the base model’s own prompted edits, without curated ground-truth edit pairs or multi-turn training sequences.

```mermaid
---
config:
  flowchart:
    padding: 6
    rankSpacing: 20
    diagramPadding: 4
---
flowchart LR
    accTitle: TailSteer training workflow
    accDescr: Cache the frozen base model’s trajectories, train TailSteer, and run the trained checkpoint for each edit.
    cache["Cache<br/>Base rollouts"] --> training["Training<br/>Steer the tail"]
    training --> inference["Inference<br/>Multi-turn edits"]
    classDef stage fill:#f1f5fa,stroke:#8da5bd,color:#23394e
    class cache,training,inference stage
```

[Step-by-step training guide →](docs/training/README.md)

## Improved multi-turn with multi-inputs creative workflows

### FLUX.2 [klein] Base 9B

**A bowl at the café** · 10 turns

![The two café owners stage a cobalt crane bowl, lemons, a carafe and a mug over ten edits. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/7978f6ed41b4c8496d9afbd360c88b71c3d0c00c/media/cafe-bowl.gif)

**At the mountain station** · 10 turns

![A traveler and her collie sit at a mountain station as a trail map, compass, books and flowers are arranged around their satchel over ten turns. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/7978f6ed41b4c8496d9afbd360c88b71c3d0c00c/media/mountain-station.gif)

*At turn 10, compare the traveler’s face and the wooden wall behind her. The base result has picked up a stronger orange cast.*

### SenseNova-U1.5-8B-MoT

**A pottery workshop** · 10 turns

![Two potters pass a blue crane bowl and rearrange lemons and a banding wheel over ten edits. Base model on the left and TailSteer on the right.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/60297b894fe09bc0a2071a92b0a18fc35a65434c/media/pottery-workshop.gif)

*At turn 10, the grain on the potters’ faces and the workshop wall makes the difference easy to see.*

**A rangefinder camera** · 10 turns

![A rangefinder camera is restyled over ten edits. The lens cap and flash are attached and removed, and the camera is placed on a folded map. Base model on the left and TailSteer on the right.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/60297b894fe09bc0a2071a92b0a18fc35a65434c/media/rangefinder-camera.gif)

### Qwen-Image-2.1

**Three leatherworkers** · 20 turns

![Three leatherworkers exchange clothes, gloves and a beret over twenty edits. The final edit returns the beret to the woman on the right. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/d7f3a7a677bb00dc21773d1fde564d8925bccd34/media/three-leatherworkers.gif)

*At turn 20, TailSteer returns the beret to the woman on the right. The base model leaves it on the counter.*

**A seamstress at work** · 20 turns

![A seamstress uses a jade sewing machine, swaps spools, measures fabric and ties a finished sample over twenty edits. Base model on the left and TailSteer on the right.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/d7f3a7a677bb00dc21773d1fde564d8925bccd34/media/seamstress.gif)

## Add & Preserve Bench

Each turn adds one object inside a fixed box. Cumulative Object Accuracy (COA) scores how many requested objects are still visible, averaged over ten turns. PSNR, SSIM and LPIPS compare the area **outside** the box with the source image at turn 10.

| Model · Base → TailSteer | COA (%) ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| FLUX.2 [klein] Base 9B | 31.02 → 31.84 | 13.85 → 19.96 | 0.289 → 0.621 | 0.524 → 0.290 |
| SenseNova-U1.5-8B-MoT | 94.93 → 94.78 | 11.23 → 18.22 | 0.166 → 0.489 | 0.607 → 0.417 |
| Qwen-Image-2.1 | 67.36 → 66.94 | 16.93 → 18.15 | 0.438 → 0.513 | 0.270 → 0.239 |
| GPT-Image-2.5 Sunburst (API) | 98.29 | 18.55 | 0.540 | 0.378 |

*Table 2, released checkpoints.* FLUX.2 reaches **19.96 dB** in outside-box PSNR, compared with **13.85 dB** for its base model and **18.55 dB** for GPT-Image-2.5 Sunburst. Sunburst retains the most requested objects inside the box.

[![Add & Preserve Bench. PSNR, SSIM and LPIPS across ten turns for Qwen, SenseNova and FLUX.2, alongside GPT-Image-2.5 Sunburst.](docs/figures/add-preserve-curves.png)](docs/figures/add-preserve-curves.png)

**Turn 10 · A concert stage (FLUX.2).** The final edit adds a small green button. Look at the musicians and lighting outside the box, then at the earlier objects still present inside it.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small green button.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/7978f6ed41b4c8496d9afbd360c88b71c3d0c00c/media/add-and-preserve-turn-10.png)

<details>
<summary><strong>Turn 10 · A church against a blue sky (SenseNova-U1.5-8B-MoT)</strong></summary>

The final edit asks for a small yellow bowl.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small yellow bowl.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/60297b894fe09bc0a2071a92b0a18fc35a65434c/media/add-and-preserve-turn-10.png)

</details>

<details>
<summary><strong>Turn 10 · A woodland scene (Qwen-Image-2.1)</strong></summary>

The final edit asks for a small yellow daisy.

![Turn 10 in the same scene. From left to right, GPT-Image-2.5 Sunburst, the base model and After TailSteer. The final request adds a small yellow daisy.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/d7f3a7a677bb00dc21773d1fde564d8925bccd34/media/add-and-preserve-turn-10.png)

</details>

[Benchmark data](https://huggingface.co/datasets/Lyricccco/Add-and-Preserve) · [Interactive comparisons](https://lyricccco.github.io/tailsteer/#results-preservation)

## Same text-to-image generation ability

**Qwen-Image-2.1.** Each tile uses the same prompt, seed and sampling schedule in both mosaics. Compare the folds of the dress, the flower-covered tram and the high-top sneaker. The base model is above TailSteer.

[![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a rooftop courier, a flowing silk dress, a flower-covered tram and a repaired sneaker.](website/assets/readme/generation-priors.jpg)](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/d7f3a7a677bb00dc21773d1fde564d8925bccd34/media/text-to-image.png)

<details>
<summary><strong>FLUX.2 [klein] Base 9B · Eleven matched generations</strong></summary>

![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a sailmaker, a glass wave, a flying koi and a white horse.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/7978f6ed41b4c8496d9afbd360c88b71c3d0c00c/media/text-to-image.png)

</details>

<details>
<summary><strong>SenseNova-U1.5-8B-MoT · Eleven matched generations</strong></summary>

![Eleven matched generations with the base mosaic above and the TailSteer mosaic below. Paired generations include a mechanical bird, a blue ice passage, an astronomer and a pomegranate.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/60297b894fe09bc0a2071a92b0a18fc35a65434c/media/text-to-image.png)

</details>

## Same single-turn image editing ability

**SenseNova-U1.5-8B-MoT.** Both models render the landscape in ink wash and replace the laptop casing with bamboo fiber. On the laptop edit, masked PSNR rises from **30.36 to 35.73 dB**. In the error maps, brighter colors indicate larger changes in the region being preserved. Gray marks excluded pixels.

![A field is rendered in ink wash. In a second image, a laptop casing is changed to bamboo fiber composite. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 30.36 to 35.73 dB.](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT-TailSteer/resolve/60297b894fe09bc0a2071a92b0a18fc35a65434c/media/single-turn-editing.png)

<details>
<summary><strong>FLUX.2 [klein] Base 9B · Graffiti portrait and guitar</strong></summary>

![A dog portrait becomes graffiti art. In a second image, a guitar is added to a girl’s hands and her arms are repositioned. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 30.24 to 37.76 dB.](https://huggingface.co/Lyricccco/FLUX.2-klein-base-9B-TailSteer/resolve/7978f6ed41b4c8496d9afbd360c88b71c3d0c00c/media/single-turn-editing.png)

</details>

<details>
<summary><strong>Qwen-Image-2.1 · Collage and embrace</strong></summary>

![A portrait is reworked as a collage. In a second image, two people are asked to hug. Columns show source, base model and TailSteer. Masked PSNR on the local edit rises from 13.73 to 14.31 dB.](https://huggingface.co/Lyricccco/Qwen-Image-2.1-TailSteer/resolve/d7f3a7a677bb00dc21773d1fde564d8925bccd34/media/single-turn-editing.png)

</details>

[GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench)

<details>
<summary><strong>Table 1 · Generation and single-turn editing scores for the released checkpoints</strong></summary>

Each cell shows the base model followed by TailSteer after 2,000 updates. Most scores stay close to the base. RISE accuracy decreases for all three backbones.

| Benchmark ↑ | FLUX.2 | SenseNova | Qwen |
| --- | ---: | ---: | ---: |
| Qwen-Image-Bench EN | 49.27 → 49.42 | 53.43 → 52.24 | 53.39 → 53.06 |
| Qwen-Image-Bench ZH | 49.16 → 49.37 | 53.25 → 52.58 | 53.34 → 53.20 |
| BizGenEval ES (%) | 9.87 → 10.97 | 45.85 → 45.73 | 57.03 → 57.38 |
| GEdit-Bench EN | 7.47 → 7.52 | 8.33 → 8.27 | 8.11 → 8.04 |
| GEdit-Bench ZH | 7.42 → 7.39 | 8.30 → 8.31 | 7.80 → 7.72 |
| RISE accuracy (%) | 14.17 → 13.61 | 31.39 → 29.44 | 20.56 → 18.06 |
| ImgEdit | 4.20 → 4.19 | 4.43 → 4.41 | 4.40 → 4.42 |

</details>

## Citation

If you use TailSteer, please cite the [arXiv paper](https://arxiv.org/abs/2611.06741v1).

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

Code is licensed under Apache 2.0. The model weights, datasets and example images carry their respective licenses. [Code license](LICENSE) · [Third-party terms](THIRD_PARTY.md)
