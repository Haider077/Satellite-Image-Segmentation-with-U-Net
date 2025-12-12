import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from unet import UNet
from dataset import SatelliteDataset
import numpy as np
import sys
from PIL import Image

# EuroSAT Classes (Sorted Alphabetically)
EUROSAT_CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

def visualize_prediction(model_path, device, image_path=None):
    # Load model
    model = UNet(n_channels=3, n_classes=10, bilinear=True)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    img = None
    mask = None
    
    if image_path:
        print(f"Loading image from {image_path}")
        img_pil = Image.open(image_path).convert('RGB')
        img = torch.from_numpy(np.array(img_pil)).permute(2, 0, 1).float() / 255.0
        # No ground truth mask for custom input
    else:
        # Get a sample from dataset
        print("Loading random sample from dataset...")
        dataset = SatelliteDataset('../data/images/eurosat/2750/')
        idx = np.random.randint(0, len(dataset))
        img, mask = dataset[idx] 
    
    # Prepare for inference
    img_tensor = img.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        pred_mask = torch.argmax(probs, dim=1).cpu().squeeze().numpy()

    # Plot
    if mask is not None:
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    else:
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        # Adjust ax array for indexing convenience: [Input, None, Prediction]
        ax = [ax[0], None, ax[1]] 
    
    # Original Image
    img_np = img.permute(1, 2, 0).numpy()
    ax[0].imshow(img_np)
    ax[0].set_title('Input Image')
    ax[0].axis('off')
    
    # Colormap setup
    cmap = plt.get_cmap('tab10')
    
    # True Mask (if available)
    if mask is not None:
        ax[1].imshow(mask, cmap=cmap, vmin=0, vmax=9)
        # Get class index from the mask (it's uniform for EuroSAT)
        class_idx = mask[0,0] if isinstance(mask, np.ndarray) else mask[0,0].item()
        ax[1].set_title(f'True Mask: {EUROSAT_CLASSES[class_idx]}')
        ax[1].axis('off')
    
    # Predicted Mask
    ax[2].imshow(pred_mask, cmap=cmap, vmin=0, vmax=9)
    ax[2].set_title('Predicted Segmentation')
    ax[2].axis('off')

    # Create Legend
    # Get colors from the colormap
    colors = [cmap(i) for i in range(10)]
    patches = [mpatches.Patch(color=colors[i], label=EUROSAT_CLASSES[i]) for i in range(10)]
    
    # Place legend outside the plot
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    plt.tight_layout()
    plt.show()
    print("Visualization complete. Check the plot window.")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Assuming a model has been trained and saved
    model_path = '../models/checkpoint_epoch5.pth' 
    
    # Check for command line argument
    user_image_path = None
    if len(sys.argv) > 1:
        # Join all arguments to handle paths with spaces that weren't quoted
        user_image_path = ' '.join(sys.argv[1:])
    
    # Check if model exists
    import os
    if os.path.exists(model_path):
        visualize_prediction(model_path, device, user_image_path)
    else:
        print(f"Model not found at {model_path}. Please train the model first.")
