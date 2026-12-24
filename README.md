# Semantic Segmentation — CNN vs Transformer vs SAM

Graduation thesis (Robotics): image semantic segmentation, comparing three different architectural approaches and evaluating feasibility of embedded-device deployment.

**Live demo:** https://huggingface.co/spaces/abcdgcc/semantic-seg-demo
**Detailed lab report (with screenshots + demo GIF):** [docs/LAB_REPORT.md](docs/LAB_REPORT.md)

## Background

The thesis mentor requested the following additions to the segmentation work (which already had DeepLabV3 implemented):

1. Experiment with a ViT (Vision Transformer) architecture
2. Experiment with SAM / SAM2 on the same task
3. Analyze embedded-device deployment feasibility

This repository implements and compares three models to address these requirements.

## Task & Dataset

- **Pascal VOC 2012**, 21 classes (background + 20 object classes), 1449 validation images
- Metrics: **mIoU** (mean Intersection over Union) and **pixel accuracy**
- Label 255 (object boundary) is ignored when computing mIoU

## Three Models Compared

| Model | Architecture | Parameters/Size | mIoU | Assigns class labels? |
|---|---|---|---|---|
| **DeepLabV3** (ResNet50) | CNN + ASPP (multi-scale atrous convolution) | ~160 MB | ~0.75–0.78 (VOC) | ✅ |
| **SegFormer-B0** | Transformer (Mix Transformer encoder + MLP decoder) | ~15 MB | ~0.80+ (ADE20K, qualitative) | ✅ |
| **SAM3** | Promptable Concept Segmentation (text-prompted) | ~1.7–3.4 GB | — (instance segmentation, no direct mIoU) | ✅ (native text prompt, per Meta's published docs) |

### Key Findings

- **DeepLabV3 (CNN):** limited local receptive field; ASPP widens it using dilated convolutions at several fixed scales (6/12/18) — still bounded, so small or unusually shaped objects and fine boundaries are sometimes missed or blurred.
- **SegFormer (Transformer):** self-attention lets every patch see the whole image from the first layer — better global context, roughly 10× smaller than DeepLabV3 while still more accurate.
- **SAM3** (Meta, Nov 2025, *"Segment Anything with Concepts"*): per Meta's documentation, it is designed to accept text concept prompts (e.g. "bicycle", "person") directly and return labeled instance masks in a single forward pass, which would remove the need for the separate classifier (CLIP) that earlier SAM versions required. This repository's SAM3 integration was added based on that published API; end-to-end verification on the deployed demo is in progress — see [docs/LAB_REPORT.md](docs/LAB_REPORT.md) for the latest verified results. Requires accepting Meta's gated-model license on Hugging Face.

## Embedded Deployment Analysis

| Model | Size | Raspberry Pi 4 (CPU) | Jetson Nano | Jetson Orin/Xavier |
|---|---|---|---|---|
| DeepLabV3-R50 | ~160 MB | ~8 s/image (not viable) | ~0.5 s/image | ~0.1 s/image |
| SegFormer-B0 | ~15 MB | ~2 s/image | ~0.2 s/image | ~0.05 s/image |
| SAM3 | ~1.7–3.4 GB | not viable | ~3 s/image (estimated) | ~0.5 s/image (estimated) |

**Conclusion:** SegFormer-B0 is the optimal choice for real-time deployment on a robot (Jetson Nano, ~10 FPS achievable with TensorRT). SAM3 is too heavy for embedded hardware and better suited to server/cloud inference.

## Project Structure

```
.
├── B3_inference.ipynb   # Main notebook: load models, run inference, compute mIoU, SAM demo
├── B3_unet_voc.ipynb    # Secondary U-Net experiment
├── app_gradio.py        # Local CPU-only demo (DeepLabV3 + SegFormer)
├── docs/                # Detailed lab report, screenshots, demo GIF
└── hf_space/            # Source deployed to Hugging Face Spaces (ZeroGPU)
    ├── app.py
    ├── requirements.txt
    └── README.md         # HF Spaces metadata card
```

## Running Locally

```bash
cd hf_space  # or use app_gradio.py at the repo root
pip install -r requirements.txt
python3 app.py
```

Open `http://127.0.0.1:7860`.

> Note: `hf_space/app.py` targets HF Spaces' ZeroGPU hardware (calls `.to("cuda")` at import time) — running it locally requires a GPU, or use `app_gradio.py` (CPU-only equivalent) to test on a machine without one.

## Deployment

The app is deployed on **Hugging Face Spaces** (ZeroGPU hardware — free, on-demand A10G GPU):
👉 https://huggingface.co/spaces/abcdgcc/semantic-seg-demo

Deployed via the Hugging Face CLI (`hf upload`) rather than `git push`, to avoid configuring a separate git credential.

## License

The source code in this repository is for academic use (graduation thesis). The pretrained models (DeepLabV3, SegFormer, SAM3) remain under their respective original licenses.
