# Object Detection Model Comparison

This project compares three state-of-the-art object detection models on the COCO 2017 dataset:

- **Faster R-CNN** (ResNet50-FPN backbone)
- **DETR** (DEtection TRansformer)
- **Grounding DINO** (Zero-shot object detection)

The goal is to visualize predictions against ground-truth annotations and benchmark inference times.

---

## Features

- Loads COCO 2017 images and annotations
- Runs inference using all three models
- Visualizes predicted and ground-truth bounding boxes
- Reports inference time for each model
- Supports GPU acceleration if available

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/object-detection-comparison.git
cd object-detection-comparison
pip install -r requirements.txt
```
