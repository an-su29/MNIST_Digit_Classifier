# MNIST Digit Classifier

A handwritten digit classifier built with PyTorch, trained on the MNIST dataset.
Achieves ~98% accuracy on the test set using a fully connected neural network.

## What it does

Given an image of a handwritten digit (0–9), the model predicts which digit it is.
It is trained on 60,000 images and tested on 10,000 images it has never seen before.

## Project structure

```
mnist-classifier/
├── model.py        # Neural network architecture
├── train.py        # Training loop — downloads data and trains the model
├── evaluate.py     # Evaluates accuracy on the test set
├── requirements.txt
└── .gitignore
```

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/an-su29/mnist-classifier.git
cd MNIST_Digit_Classifier
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

**Train the model** (downloads MNIST dataset automatically on first run):
```bash
python train.py
```

**Evaluate accuracy:**
```bash
python evaluate.py
```

Expected output:
```
Test accuracy: 97.98%
Correctly classified 9785 out of 10000 digits
```

## Model architecture

- Input: 784 neurons (28×28 pixel image flattened)
- Hidden layer 1: 256 neurons + ReLU + Dropout(0.2)
- Hidden layer 2: 128 neurons + ReLU + Dropout(0.2)
- Output: 10 neurons (one per digit class 0–9)

## Results

| Metric | Value |
|--------|-------|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Epochs | 5 |
| Test accuracy | ~98% |

## Tech stack

- Python 3.13.2
- PyTorch
- torchvision
- matplotlib
- numpy

