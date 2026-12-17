# Object Detection Model Comparison

This project provides a visual comparison of modern object detection models, helping to understand differences in accuracy, detection style, and inference speed on real-world images.  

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

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate object-detection
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

### Configuration

Authenticate with Hugging Face  

The script calls `huggingface_hub.login` and loads Grounding DINO (`IDEA-Research/grounding-dino-base`) from the Hugging Face Hub.  
Set the `HF_TOKEN` environment variable, or open `compare_object_detectors.py` and replace:  

```python
hf_token = "YOUR_HUGGINGFACE_TOKEN"
```

---

## Usage

Run the comparison script:

```bash
python compare_object_detectors.py
```

The script will download COCO annotations, run inference on 5 sample images, and show visualizations comparing predicted vs ground-truth boxes for each model.

Results  

Red boxes: Faster R-CNN predictions  
Orange boxes: DETR predictions  
Blue boxes: Grounding DINO predictions  
Green boxes: Ground-truth annotations  

Example output images will be displayed in separate matplotlib windows. The repository does not store saved outputs or timing logs, and the README reports no benchmark numbers.

---

## Repository Contents

| File | Description |
|------|-------------|
| `compare_object_detectors.py` | Script version. |
| `notebooks/compare_object_detectors.ipynb` | Notebook version with saved outputs (about 15 MB because output images are embedded). |
| `requirements.txt`, `environment.yml` | Dependencies (minimum versions only). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |
