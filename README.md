# Parking Space Availability Detection

A deep learning project using YOLOv8 to detect available and occupied parking spaces in real-time.

## Overview

This project implements a parking space detection system that can automatically identify and classify parking spaces as either vacant or occupied using computer vision and deep learning techniques.

## Features

- Real-time parking space detection
- Binary classification: vacant/occupied spaces
- Built with YOLOv8 object detection model
- Trained on custom parking space dataset
- High accuracy with mAP50-95 of 0.994

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- Roboflow
- PyTorch
- OpenCV
- Google Colab (for training)

## Model Training

- Dataset: Custom parking space dataset with 782 images
- Training split: 714 training images, 68 validation images
- Model architecture: YOLOv8s
- Training duration: 50 epochs (0.257 hours)
- Best model performance:
  - Box Loss: 0.1726
  - Classification Loss: 0.1306
  - DFL Loss: 0.7816
  - mAP50: 0.995
  - mAP50-95: 0.994

## Installation

1. Install required packages:
```bash
pip install ultralytics roboflow
```

2. Clone this repository:
```bash
git clone [repository-url]
```

## Usage

1. Load the trained model:
```python
from ultralytics import YOLO
model = YOLO('path/to/best.pt')
```

2. Run inference:
```python
results = model.predict(source='path/to/image.jpg')
```

## Dataset

The dataset was created and managed using Roboflow, containing:
- 2 classes: 'vacant' and 'taken' parking spaces
- 4,688 labeled instances
- Images of parking lots in various conditions

## Results

The model achieves:
- 99.9% Precision
- 99.9% Recall
- 99.5% mAP50
- 99.4% mAP50-95

## License

[Specify your license here]

## Acknowledgments

- Dataset hosted on Roboflow
- YOLOv8 by Ultralytics
- Training infrastructure provided by Google Colab