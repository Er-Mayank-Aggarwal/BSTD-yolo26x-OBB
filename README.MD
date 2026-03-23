# Indic Scene Text Detection using YOLOv26-OBB

This repository contains the experimental setup, training metrics, and inference results for detecting multi-oriented and watermark-style Indic scene text using an Oriented Bounding Box (OBB) object detection architecture.

## 📌 Objective

Standard object detection models utilizing rectangular bounding boxes often struggle with aligned, rotated, or watermark text. The objective of this project is to establish a quantitative baseline for complex text detection using **YOLO-OBB** (Angled bounding boxes) to accurately localize text regardless of its orientation.

## 📊 Dataset

* **Dataset Used:** [BharatSceneTextDataset (BSTD)](https://github.com/Bhashini-IITJ/BharatSceneTextDataset)
* **Modifications:** The dataset was pre-processed and converted into the YOLO-OBB format to support angled annotations.

## ⚙️ Experimental Setup & Hyperparameters

Due to the requirement of preserving fine text details, a high input resolution (`imgsz: 1280`) was utilized. To accommodate this memory footprint, the training was distributed across dual GPUs.

| Parameter | Value |
| :--- | :--- |
| **Model Architecture** | YOLO-OBB (`yolo26x-obb.pt`) |
| **Bounding Box Type** | Rectangular (Oriented Bounding Box) |
| **Hardware** | 2x NVIDIA T4 GPUs |
| **Input Resolution** | 1280 x 1280 |
| **Batch Size** | 2 |
| **Optimizer** | AdamW |
| **Initial Learning Rate (lr0)** | 0.0003 |
| **Weight Decay** | 0.0005 |

## 🛑 Training Process & Stopping Criteria

The model was trained for a total of **115 epochs** across two continuous sessions. 

**Stopping Criteria:** The training was manually halted at epoch 115 due to metric convergence. Validation metrics (`mAP@0.5`) formed a distinct plateau between 0.805 and 0.817 for the final 20 epochs, and validation losses (`val/box_loss` and `val/cls_loss`) ceased to meaningfully decrease, indicating that further training would yield diminishing returns.

## 📈 Final Evaluation Metrics

The following metrics were achieved on the validation set at the final epoch of training:

| Metric | Score |
| :--- | :--- |
| **Precision (P)** | 0.7936 |
| **Recall (R)** | 0.7348 |
| **F1-Score** | 0.7630 |
| **mAP@0.5** | 0.8137 |
| **mAP@0.5:0.95** | 0.5968 |

## 🖼️ Visualizations

### 1. Training & Validation Loss Curves
*(The graph below demonstrates the plateauing of validation metrics, justifying the stopping criteria).*

![Combined Loss Curves](./runs/Results.png)

### 2. Polygon Detection Samples
*(Sample predictions demonstrating tight polygon bounding boxes around multi-oriented text).*

![Sample Prediction 1](./sample_predictions/output_1.jpg)

![Sample Prediction 2](./sample_predictions/output_2.jpg)

![Sample Prediction 3](./sample_predictions/output_3.jpg)


## How to Run Inference
Because the model weights exceed GitHub's 100MB file limit, they are hosted separately. 

**Download the weights here:** * https://drive.google.com/file/d/1Wc1KaRxVBCF8t-ExTsSGq8euL7l0Kfwa/view

Once downloaded, place `best.pt` inside a `weights/` folder in your cloned repository. Then, install the required dependencies:

```bash
pip install ultralytics
```

Then, run the following Python script to perform inference:

```bash
from ultralytics import YOLO

# Load the trained OBB model
model = YOLO('weights/best.pt')

# Run inference on an image
results = model('path/to/your/image.jpg', save=True)
```