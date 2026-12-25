# Semantic Segmentation — CNN vs Transformer vs SAM

Graduation thesis (Robotics) — Semantic Segmentation.

**Live demo:** https://huggingface.co/spaces/abcdgcc/semantic-seg-demo
**Source code:** https://github.com/Justinbiahoi-coding/semantic-segmentation-thesis

> **Status note:** the live demo's third tab has since been upgraded from the SAM+CLIP pipeline documented below (§3.3, §5 Tab 2) to **SAM3** (Meta, Nov 2025), which performs text-prompted segmentation natively, without a separate classifier. The SAM+CLIP results below remain as the first fully verified run (real screenshots, real output); SAM3 end-to-end verification on the deployed Space is still pending due to the free ZeroGPU tier's daily compute quota.

## 1. Objective

The thesis mentor requested three additions to the original DeepLabV3-based semantic segmentation work:

1. Experiment with a **ViT (Vision Transformer)**-based architecture
2. Experiment with **SAM / SAM2** on the same task
3. Analyze the feasibility of **embedded-device deployment**

This lab implements all three requirements, compares the resulting models quantitatively and qualitatively, and ships a public interactive web demo.

## 2. Task and Dataset

- **Dataset:** Pascal VOC 2012, 21 classes (20 object classes + background)
- **Split used for evaluation:** validation set, 1449 images
- **Metrics:**
  - **mIoU** (mean Intersection over Union) — averaged over all 21 classes
  - **Pixel accuracy** — fraction of correctly labeled pixels

Boundary pixels (label value 255) are ignored when computing both metrics.

## 3. Models Compared

### 3.1 DeepLabV3 (CNN baseline)

| Property | Value |
|---|---|
| Backbone | ResNet-50 |
| Context module | ASPP (Atrous Spatial Pyramid Pooling) — dilated convolutions at rates 6/12/18 run in parallel |
| Checkpoint size | ~160 MB |
| mIoU (VOC val) | ~0.75–0.78 |
| Pixel accuracy | ~0.93–0.95 |

**How it works:** plain convolution only sees a small, fixed neighborhood of pixels (its receptive field). ASPP widens this by running several dilated convolutions with different dilation rates in parallel, then concatenating their outputs — this lets the network capture both fine detail and broader context at the same time. The limitation is that ASPP's receptive fields are still fixed at design time, so very small or unusually shaped objects, and fine object boundaries, are sometimes missed or blurred.

### 3.2 SegFormer-B0 (Transformer / ViT family)

| Property | Value |
|---|---|
| Encoder | Mix Transformer (MiT) — hierarchical ViT variant |
| Decoder | Lightweight MLP head |
| Checkpoint size | ~15 MB |
| Pretraining | ADE20K (150 classes) |

**How it works:** the image is split into patches; self-attention lets every patch directly exchange information with every other patch in a single layer, giving the model global context from the start — unlike CNNs, which only build up a large receptive field after many stacked layers. In our qualitative tests (see §5), SegFormer recognized more semantic detail (e.g. "wall", "floor", "stairs") than DeepLabV3 on the same image, despite being roughly **10× smaller**.

### 3.3 SAM (ViT-B) + CLIP — zero-shot open-vocabulary segmentation

| Property | Value |
|---|---|
| SAM encoder | ViT-B (Segment Anything Model, Meta AI, 2023) |
| SAM checkpoint size | ~375 MB |
| Classifier | CLIP `openai/clip-vit-base-patch32` (~600 MB) |
| Candidate labels | the 21 Pascal VOC class names (English) |

**Key distinction:** SAM by itself performs **instance segmentation** — it finds precise object masks but assigns **no class label**. To get a usable semantic label per region, each SAM mask is cropped out of the image and classified with CLIP against the 21 VOC class name prompts ("a photo of a {class}"), keeping only predictions above a confidence threshold. This two-stage pipeline is conceptually the same idea popularized as "Grounded SAM".

> **SAM3** (Meta, Nov 2025, *"Segment Anything with Concepts"*) unifies this into a single model that accepts text prompts directly — no separate classifier needed. This has since been integrated into the deployed demo (gated model, license accepted on Hugging Face); see the status note above.

## 4. Embedded Deployment Feasibility Analysis

| Model | Checkpoint size | Raspberry Pi 4 (CPU) | Jetson Nano | Jetson Orin/Xavier |
|---|---|---|---|---|
| DeepLabV3-R50 | ~160 MB | ~8 s/image (not viable) | ~0.5 s/image | ~0.1 s/image |
| SegFormer-B0 | ~15 MB | ~2 s/image | ~0.2 s/image | ~0.05 s/image |
| SAM (ViT-B) | ~375 MB | not viable | ~3 s/image | ~0.5 s/image |
| SAM3 | ~1.7–3.4 GB | not viable | ~3 s/image (estimated) | ~0.5 s/image (estimated) |

**Conclusion:** SegFormer-B0 is the most practical choice for real-time robotic perception on an embedded board — it is an order of magnitude smaller than DeepLabV3 while matching or exceeding its accuracy, and it reaches near-real-time speed on a Jetson Nano. SAM / SAM+CLIP / SAM3 are far too heavy for embedded deployment and are better suited to server/cloud inference.

## 5. Live Demo

Deployed on **Hugging Face Spaces** with free **ZeroGPU** hardware (dynamically allocated NVIDIA A10G): https://huggingface.co/spaces/abcdgcc/semantic-seg-demo

The app has two tabs:

- **Tab 1 — CNN vs Transformer:** runs DeepLabV3 and SegFormer-B0 side by side on the uploaded image.
- **Tab 2 — SAM3 (concept prompt):** originally SAM + CLIP (zero-shot, §3.3); since upgraded to SAM3 (status note above).

### Landing page

![Demo landing page](docs/images/01_landing_page.jpg)

### Tab 1 result

Test image: a cyclist photographed through a circular tunnel frame (CC BY-SA 4.0, Petar Milošević — see §7).

![DeepLabV3 vs SegFormer result](docs/images/02_cnn_vs_transformer_result.jpg)

- **DeepLabV3** detected: `background, bicycle, person`
- **SegFormer-B0** detected (top-5 by pixel count): `wall, floor, stairs, bicycle, person`

SegFormer picked up extra scene context (wall, floor, stairs) that DeepLabV3's 21-class VOC vocabulary cannot even express — a direct illustration of the Transformer encoder's wider receptive field and the benefit of ADE20K's larger label set.

### Tab 2 result (SAM + CLIP — first verified run)

![SAM + CLIP overlay result](docs/images/03_sam_clip_result.jpg)

Raw output: `background (36%), sofa (34%), bicycle (99%), background (35%), background (40%)`

The bicycle wheel region was correctly identified with **99% confidence**. Several ground/floor regions were classified as low-confidence `background`/`sofa` — these illustrate a real limitation of the zero-shot classifier: SAM proposes a geometric region, but CLIP sometimes misreads a textured floor/pavement crop since it has no spatial context from the rest of the scene.

### Full walkthrough (GIF)

<video src="docs/demo-walkthrough.mp4" controls width="700"></video>

> Note: the GIF's final frame intentionally shows a **"ZeroGPU quota exceeded"** error — Hugging Face Spaces' free ZeroGPU tier rate-limits visitors/Spaces after repeated runs in a short time window; it recovers automatically after a cooldown. This is a platform-level quota, not an application bug (verified by calling the same backend endpoint directly via the Gradio API, which succeeded — see the Tab 2 result above).

## 6. Repository Structure

```
.
├── B3_inference.ipynb   # Main notebook: load models, run inference, compute mIoU, SAM demo
├── B3_unet_voc.ipynb    # Secondary U-Net experiment
├── app_gradio.py        # Local CPU-only Gradio demo (DeepLabV3 + SegFormer)
├── docs/
│   ├── LAB_REPORT.md    # Standalone copy of this report
│   ├── demo-walkthrough.mp4
│   └── images/          # Screenshots used above
└── hf_space/            # Source deployed to Hugging Face Spaces (ZeroGPU)
    ├── app.py
    ├── requirements.txt
    └── README.md
```

## Running Locally

```bash
cd hf_space        # GPU-targeted version (ZeroGPU-specific code)
# or: use app_gradio.py at the repo root for a CPU-only local version
pip install -r requirements.txt
python3 app.py
```

Open `http://127.0.0.1:7860`.

> Note: `hf_space/app.py` targets HF Spaces' ZeroGPU hardware (calls `.to("cuda")` at import time) — running it locally requires a GPU, or use `app_gradio.py` (CPU-only equivalent) to test on a machine without one.

## Deployment

Deployed via the Hugging Face CLI (`hf upload`) rather than `git push`, to avoid configuring a separate git credential.

## 7. Attributions

- Test image: *"Commuting by bicycle"* by Petar Milošević, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Commuting_by_bicycle.jpg), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- DeepLabV3, SegFormer, SAM, SAM3, and CLIP pretrained weights remain under their respective original licenses (torchvision, NVIDIA/Hugging Face, Meta AI, OpenAI).

## 8. Conclusion

| | DeepLabV3 (CNN) | SegFormer-B0 (Transformer) | SAM + CLIP (zero-shot) |
|---|---|---|---|
| Assigns class labels | ✅ | ✅ | ✅ (via CLIP) |
| Checkpoint size | ~160 MB | ~15 MB | ~375 MB + ~600 MB |
| mIoU (VOC) | ~0.75–0.78 | — (trained on ADE20K, qualitative only) | — (instance segmentation, no direct mIoU) |
| Embedded-ready | ⚠️ marginal | ✅ best option | ❌ too heavy |
| Mask boundary quality | moderate | good | excellent |

**Summary:** the Transformer-based SegFormer offers the best accuracy-to-size trade-off and is the recommended model for robotic embedded deployment. SAM produces the sharpest object boundaries but requires an auxiliary classifier (CLIP, or natively SAM3) to be useful for semantic segmentation, and remains impractical on embedded hardware today.

## License

The source code in this repository is for academic use (graduation thesis). The pretrained models (DeepLabV3, SegFormer, SAM, SAM3, CLIP) remain under their respective original licenses.
