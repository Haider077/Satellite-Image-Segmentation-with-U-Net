# Satellite Image Segmentation with U-Net

## Overview
This project implements a U-Net architecture to classify and segment satellite imagery. While standard CNNs are excellent at image-level classification ("This is a city"), they often lose spatial fidelity due to pooling operations. This project uses a U-Net to demonstrate how to retain both context and spatial precision, enabling pixel-level analysis.

## Design Decisions

### 1. The Architecture: U-Net
We chose U-Net over standard architectures (like ResNet or VGG) because of its unique **Encoder-Decoder** structure with **Skip Connections**.

*   **The Encoder (Left Side)**: Acts like a standard CNN. It applies convolutions (`DoubleConv`) and max-pooling (`Down`) to progressively downsample the image. This extracts high-level features and context ("What is in the image?") but sacrifices spatial resolution.
*   **The Decoder (Right Side)**: Upsamples the feature maps (`Up`) back to the original image size. It attempts to reconstruct the image details.
*   **Skip Connections**: This is the critical design choice. We "copy and paste" high-resolution feature maps from the Encoder directly to the corresponding layers in the Decoder. This allows the model to combine deep semantic information with shallow, high-resolution details ("Where is it?"), resulting in precise segmentation maps.

### 2. Data Strategy (EuroSAT Adaptation)
We are using the **EuroSAT** dataset, which is typically used for image classification (one label per image).
*   **Adaptation**: To train a segmentation model (which expects a label per pixel), we generate synthetic ground truth masks. For an image labeled "Forest", we create a mask where *every* pixel is labeled "Forest".
*   **Goal**: This forces the U-Net to learn the textural and spectral features of "Forest" across the entire spatial extent, effectively turning a classification task into a dense segmentation task.

### 3. Loss Function, Optimization & Metrics
*   **Loss**: `CrossEntropyLoss`. This is the standard loss for multi-class classification. It compares the predicted class probability distribution for each pixel against the true class label.
*   **Optimizer**: `RMSprop`. We selected RMSprop (with momentum) as it is a robust optimizer that often performs well for segmentation tasks, adapting learning rates for different parameters.
*   **Metrics**: We track both **Pixel Accuracy** and **Mean Intersection over Union (mIoU)**. While accuracy tells us the percentage of correctly classified pixels, mIoU provides a more robust measure of segmentation quality by calculating the overlap between the predicted and ground truth regions for each class.

## Libraries & Tools

*   **PyTorch**: The core deep learning framework used for building the computation graph and training the model.
*   **Torchvision**: Used for data utilities and transforms.
*   **Pillow (PIL)**: For robust image loading and manipulation.
*   **NumPy**: For efficient numerical array operations and mask generation.
*   **Matplotlib**: For visualizing the input images, ground truth masks, and model predictions side-by-side.
*   **tqdm**: For progress tracking during training loops.

## Project Structure

*   `src/unet.py`: Defines the `UNet` class along with its building blocks: `DoubleConv`, `Down` (pooling), `Up` (upscaling + skip connection), and `OutConv`.
*   `src/dataset.py`: Custom PyTorch `Dataset` class that recursively finds EuroSAT images and generates corresponding segmentation masks on the fly.
*   `src/train.py`: The training loop. It handles forward passes, backpropagation, and evaluates the model using both Accuracy and mIoU metrics.
*   `src/visualize.py`: Inference script to load a trained model and visualize results. It supports testing on random dataset samples or custom user-provided images, complete with a class legend.

## How to Run

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Train the Model**:
    ```bash
    cd src
    python train.py
    ```
    *This will train the model for 5 epochs and save checkpoints to `../models/`.*

3.  **Visualize Results**:
    ```bash
    # Test on a random image from the dataset
    python visualize.py

    # Test on a specific image (supports spaces in paths)
    python visualize.py /path/to/your/image.jpg
    ```
