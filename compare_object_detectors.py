# -----------------------------
# Imports
# -----------------------------
import os
import json
import pathlib
import time
import urllib.request
import zipfile

import pandas as pd
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from transformers import DetrForObjectDetection, DetrImageProcessor, pipeline
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# -----------------------------
# Hugging Face Authentication
# -----------------------------
from huggingface_hub import login
hf_token = os.getenv("HF_TOKEN", "YOUR_HUGGINGFACE_KEY")
login(hf_token)

# -----------------------------
# Download and extract COCO annotations
# -----------------------------
pathlib.Path("coco2017").mkdir(exist_ok=True)
url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
zip_path = "coco2017/annotations.zip"
urllib.request.urlretrieve(url, zip_path)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("coco2017")

json_path = "coco2017/annotations/instances_train2017.json"
with open(json_path, "r") as f:
    data = json.load(f)

images = pd.DataFrame(data["images"])
annotations = pd.DataFrame(data["annotations"])
categories = pd.DataFrame(data["categories"])

# -----------------------------
# Create results folder
# -----------------------------
pathlib.Path("results").mkdir(exist_ok=True)

# -----------------------------
# Device setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load models
# -----------------------------
# Faster R-CNN
faster_rcnn = fasterrcnn_resnet50_fpn(pretrained=True).eval().to(device)

# DETR
detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
detr = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").eval().to(device)

# Grounding DINO
gdino_pipe = pipeline(
    "zero-shot-object-detection",
    model="IDEA-Research/grounding-dino-base",
    device=0 if device == "cuda" else -1,
    use_auth_token=hf_token
)
gdino_prompts = [cat["name"] for cat in categories.to_dict(orient="records")]

# -----------------------------
# Plotting function (show + save)
# -----------------------------
def plot_results(img, pred_boxes, gt_boxes, title, color='r', save_path=None):
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)

    # Predictions
    for box in pred_boxes:
        x1, y1, x2, y2 = box
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            edgecolor=color, facecolor='none', linewidth=2
        ))

    # Ground-truth
    for bbox in gt_boxes:
        x, y, w, h = bbox
        ax.add_patch(patches.Rectangle(
            (x, y), w, h,
            edgecolor='g', facecolor='none', linewidth=2
        ))

    ax.set_title(title)
    if save_path:
        plt.savefig(save_path)
    plt.show()  # Display interactively

# -----------------------------
# Run inference
# -----------------------------
num_images = 5
threshold = 0.5
detr_threshold = 0.7

for i in range(num_images):
    img_url = images.loc[i, "coco_url"]
    image_id = images.loc[i, "id"]
    img = Image.open(urllib.request.urlopen(img_url)).convert("RGB")
    gt_boxes = annotations[annotations["image_id"] == image_id]["bbox"].values.tolist()

    # -----------------------------
    # Faster R-CNN
    # -----------------------------
    img_tensor = F.to_tensor(img).unsqueeze(0).to(device)
    start = time.time()
    with torch.no_grad():
        outputs_frcnn = faster_rcnn(img_tensor)
    frcnn_time = time.time() - start

    pred_boxes_frcnn = outputs_frcnn[0]['boxes']
    pred_scores = outputs_frcnn[0]['scores']
    keep = pred_scores > threshold
    pred_boxes_frcnn = pred_boxes_frcnn[keep].cpu().tolist()

    plot_results(
        img,
        pred_boxes_frcnn,
        gt_boxes,
        f"Image {i} - Faster R-CNN\nInference time: {frcnn_time:.3f}s",
        color='r',
        save_path=f"results/image_{i}_frcnn.png"
    )

    # -----------------------------
    # DETR
    # -----------------------------
    inputs = detr_processor(images=img, return_tensors="pt").to(device)
    start = time.time()
    with torch.no_grad():
        outputs_detr = detr(**inputs)
    detr_time = time.time() - start

    target_sizes = torch.tensor([img.size[::-1]])
    detr_results = detr_processor.post_process_object_detection(
        outputs_detr, target_sizes=target_sizes, threshold=detr_threshold
    )[0]

    pred_boxes_detr = detr_results["boxes"].cpu().tolist()
    plot_results(
        img,
        pred_boxes_detr,
        gt_boxes,
        f"Image {i} - DETR\nInference time: {detr_time:.3f}s",
        color='orange',
        save_path=f"results/image_{i}_detr.png"
    )

    # -----------------------------
    # Grounding DINO
    # -----------------------------
    start = time.time()
    gdino_results = gdino_pipe(img, gdino_prompts, box_threshold=0.3)
    gdino_time = time.time() - start

    gdino_boxes = [
        [float(box['xmin']), float(box['ymin']), float(box['xmax']), float(box['ymax'])]
        for item in gdino_results for box in [item['box']]
    ]

    plot_results(
        img,
        gdino_boxes,
        gt_boxes,
        f"Image {i} - Grounding DINO\nInference time: {gdino_time:.3f}s",
        color='b',
        save_path=f"results/image_{i}_gdino.png"
    )

    print(f"Image {i} processed: Faster R-CNN {frcnn_time:.3f}s, DETR {detr_time:.3f}s, Grounding DINO {gdino_time:.3f}s")