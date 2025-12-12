import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from unet import UNet
from dataset import SatelliteDataset
import os
from tqdm import tqdm
import torch.nn.functional as F

def train_model(model, device, epochs=5, batch_size=4, learning_rate=1e-5, save_checkpoint=True):
    # 1. Create dataset
    root_dir = '../data/images/eurosat/2750/'
    
    dataset = SatelliteDataset(root_dir)
    n_val = int(len(dataset) * 0.1)
    n_train = len(dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True)

    # 2. Set up optimizer and loss
    optimizer = optim.RMSprop(model.parameters(), lr=learning_rate, weight_decay=1e-8, momentum=0.9)
    criterion = nn.CrossEntropyLoss() 

    # 3. Training loop
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch
                
                images = images.to(device)
                true_masks = true_masks.to(device)

                masks_pred = model(images)
                loss = criterion(masks_pred, true_masks)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                pbar.update(images.shape[0])
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss (batch)': loss.item()})

        # Validation
        val_acc, val_miou = evaluate(model, val_loader, device)
        print(f'Validation Accuracy: {val_acc:.4f} | mIoU: {val_miou:.4f}')

        if save_checkpoint:
            os.makedirs('../models', exist_ok=True)
            torch.save(model.state_dict(), f'../models/checkpoint_epoch{epoch + 1}.pth')

def calculate_miou(preds, targets, n_classes, epsilon=1e-6):
    """
    Calculates the Mean Intersection over Union (mIoU) for a batch of predictions.
    """
    # 1. Convert logits to class indices (Batch, H, W)
    pred_indices = torch.argmax(preds, dim=1)
    
    # 2. Flatten
    pred_indices = pred_indices.view(-1)
    targets = targets.view(-1)
    
    ious = []
    
    # 3. Iterate over each class
    for cls in range(n_classes):
        pred_mask = (pred_indices == cls)
        target_mask = (targets == cls)
        
        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()
        
        if union == 0:
            continue  
            
        iou = (intersection + epsilon) / (union + epsilon)
        ious.append(iou)
        
    return torch.stack(ious).mean().item()

def evaluate(model, dataloader, device):
    model.eval()
    num_val_batches = len(dataloader)
    score = 0
    miou_score = 0
    
    # Iterate over the validation set
    with torch.no_grad():
        for batch in dataloader:
            image, mask_true = batch
            image = image.to(device)
            mask_true = mask_true.to(device)
            
            mask_pred_logits = model(image)
            
            # Calculate accuracy
            mask_pred_indices = torch.argmax(mask_pred_logits, dim=1)
            score += (mask_pred_indices == mask_true).float().mean().item()
            
            # Calculate mIoU
            miou_score += calculate_miou(mask_pred_logits, mask_true, model.n_classes)

    model.train()
    return score / num_val_batches, miou_score / num_val_batches

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device {device}')

    # n_channels=3 for RGB images
    # n_classes=10 for EuroSAT classes
    model = UNet(n_channels=3, n_classes=10, bilinear=True)
    model.to(device)

    try:
        train_model(model, device)
    except KeyboardInterrupt:
        print('Interrupted')
        try:
            torch.save(model.state_dict(), '../models/INTERRUPTED.pth')
        except ImportError:
            pass
