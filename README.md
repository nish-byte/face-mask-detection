# Face Mask Detection: Traditional ML and Deep Learning

A comparative computer vision project exploring traditional machine learning, convolutional neural networks and transfer learning for binary face mask classification.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E)

## Overview

This academic project investigates multiple approaches to classifying images into two categories: Mask and No Mask.

The implementation progresses from handcrafted image features and support vector machines to convolutional neural networks and pretrained deep learning architectures.

## Key Features

- Traditional machine learning using HOG and SVM.
- Haar Cascade-based face detection.
- Custom TensorFlow/Keras convolutional neural network.
- AlexNet and VGG16 transfer learning.
- GoogLeNet training implementation.
- Additional ResNet50 and MobileNetV2 model definitions.
- Real-time webcam detection using OpenCV.
- Classification reports and model evaluation.
- Apple Silicon MPS, CUDA and CPU device selection.

## Model Performance

Recorded validation results:

| Model | Accuracy | Validation Samples |
|---|---:|---:|
| AlexNet | 98.93% | 1216 |
| VGG16 | 99.75% | 1216 |

The validation dataset contains 616 Mask images and 600 No Mask images.

### VGG16 Confusion Matrix

| Actual / Predicted | Mask | No Mask |
|---|---:|---:|
| Mask | 616 | 0 |
| No Mask | 3 | 597 |

VGG16 correctly classified 1213 of 1216 validation images.

The original evaluation reports and VGG16 training history are available in `review2/outputs/`.

These are recorded validation results, not independently verified test-set or real-world performance guarantees.

## Methodology

### Initial Implementation

A custom TensorFlow/Keras CNN using:

- 128 x 128 input images.
- Three convolutional layers.
- Max pooling.
- Dense classification layers.
- Dropout regularization.
- Adam optimizer.
- Binary cross-entropy loss.

### Review 1: Traditional Machine Learning

The traditional machine learning implementation uses:

- OpenCV and Haar Cascade face detection.
- Grayscale conversion and image resizing.
- Histogram of Oriented Gradients (HOG).
- 8100-dimensional feature vectors.
- Linear Support Vector Machine.
- Joblib model serialization.

### Review 2: Deep Learning

The deep learning implementation uses PyTorch and Torchvision.

Training configuration includes:

- 224 x 224 input images.
- Batch size of 32.
- Random horizontal flipping.
- Random rotation.
- ImageNet normalization.
- Pretrained model weights.

The VGG16 transfer learning implementation freezes the pretrained convolutional feature extractor and replaces the original classifier with a smaller binary classification head.

The recorded VGG16 training history contains 10 epochs.

## System Architecture

```mermaid
flowchart TD
    A[Input Image or Webcam] --> B[Image Preprocessing]
    B --> C[Traditional ML]
    B --> D[Deep Learning]
    C --> E[HOG Feature Extraction]
    E --> F[Linear SVM]
    D --> G[CNN and Transfer Learning]
    G --> H[AlexNet / VGG16 / GoogLeNet]
    F --> I[Mask or No Mask]
    H --> I
    I --> J[Evaluation and Visualization]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| OpenCV | Image processing and webcam capture |
| Scikit-image | HOG feature extraction |
| Scikit-learn | SVM and evaluation metrics |
| TensorFlow / Keras | Custom CNN |
| PyTorch / Torchvision | Transfer learning |
| NumPy | Numerical processing |
| Matplotlib | Visualization |
| Joblib | Model serialization |

## Project Structure

```text
face-mask-detection/
├── train_model.py
├── predict.py
├── camera_test.py
├── review1/
│   ├── face_detection.py
│   ├── feature_extraction.py
│   ├── train_svm.py
│   ├── evaluate.py
│   └── predict.py
├── review2/
│   ├── src/
│   │   ├── models.py
│   │   ├── dataset.py
│   │   ├── train_alexnet.py
│   │   ├── train_vgg16.py
│   │   ├── train_googlenet.py
│   │   ├── vgg16_transfer.py
│   │   └── evaluation and prediction scripts
│   └── outputs/
│       ├── reports/
│       └── vgg16_training_history.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/nish-byte/face-mask-detection.git
cd face-mask-detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The original development environment used Python 3.12.

Dependency versions and platform compatibility may require adjustment.

## Dataset Preparation

The training scripts expect dataset directories with the following structure:

```text
dataset/
├── Train/
│   ├── Mask/
│   └── No Mask/
└── Validation/
    ├── Mask/
    └── No Mask/
```

The original implementation maintains separate dataset directories for different review stages.

Dataset images, extracted features and trained model checkpoints are excluded from version control.

Obtain the original dataset or a compatible dataset with appropriate usage permissions before training.

## Training

### Traditional Machine Learning

```bash
cd review1
python feature_extraction.py
python train_svm.py
python evaluate.py
```

### Deep Learning

From the repository root:

```bash
cd review2/src
python train_alexnet.py
python train_vgg16.py
```

Evaluation scripts:

```bash
python evaluate_alexnet.py
python evaluate_vgg16.py
```

Training and evaluation require the appropriate dataset, dependencies and model artifacts.

## Limitations

- Recorded results are based on the supplied validation dataset.
- Independent external test-set performance has not been established.
- Dataset provenance and redistribution permissions require verification.
- Real-world performance may vary with lighting, camera quality, occlusion and image distribution.
- Not all implemented model architectures have documented evaluation results.
- Trained model checkpoints are not distributed with this repository.
- A fresh installation and complete reproduction of results have not been independently verified.

## Project Status

Preserved academic computer vision implementation for educational and portfolio purposes.

