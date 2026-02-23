# Multi-label Image Classification Project

This project implements a deep learning solution for a multilabel classification problem with 4 attributes (Attr1, Attr2, Attr3, Attr4).

## Project Structure
- `aimonk_multilabel.ipynb`: A comprehensive Jupyter Notebook containing all sections: data processing, model building, training, and observations.
- `train_script.py`: Standalone script for training the model and saving the weight file and loss curve.
- `inference_script.py`: Standalone script to run inference on a single image.
- `labels.txt`: Input labels.
- `images/`: Folder containing images.

## Features
- **Architecture**: Fine-tuned MobileNetV2 (pre-trained on ImageNet).
- **Masked Loss**: Custom Binary Cross-Entropy loss that handles 'NA' labels by masking them out.
- **Imbalance Handling**: Weighted Binary Cross-Entropy to account for skewed class distributions.
- **Sigmoid Activation**: Used in the output layer for independent class probabilities.
- **Data Augmentation**: Includes flips, rotations, and zooms.

## How to Run
### 1. Training
To train the model, run:
```bash
python train_script.py
```
This will produce:
- `aimonk_multilabel_model.h5`: The trained model file.
- `loss_curve.png`: Plot of training loss vs iteration.

### 2. Inference
To predict attributes for an image:
```bash
python inference_script.py images/image_0.jpg
```

## Observations and Techniques
- **Handling NA**: We chose a masked loss approach instead of dropping images. This allows the model to utilize partial information (e.g., if Attr1 is known but Attr2 is NA, the image still contributes to Attr1 training).
- **Handling Imbalance**: We calculated importance weights for each class and applied them inside the BCE loss. Classes with fewer examples get higher weights.
- **Preprocessing**: Images are resized to 224x224 and normalized using MobileNet's standard preprocessing (scaling to [-1, 1]).

## Potential Improvements
- **Learning Rate Scheduling**: Using `ReduceLROnPlateau` could help in getting better convergence during fine-tuning.
- **Focal Loss**: For even more skewed data, Focal Loss might better focus on "hard" examples than weighted BCE.
- **Ensemble**: Combining MobileNetV2 with EfficientNet could boost accuracy.
