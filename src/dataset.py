import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import os
import glob

class SatelliteDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # EuroSAT structure: root_dir/ClassName/Image.jpg
        # We will treat this as a segmentation task where the mask is the class label for the whole image.
        
        self.classes = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.classes.sort()
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.image_paths = []
        self.image_labels = []
        
        print(f"Found classes: {self.classes}")
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            fnames = glob.glob(os.path.join(cls_dir, '*.jpg'))
            self.image_paths.extend(fnames)
            self.image_labels.extend([self.class_to_idx[cls_name]] * len(fnames))
            
        print(f"Total images found: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, i):
        img_path = self.image_paths[i]
        label = self.image_labels[i]
        
        img = Image.open(img_path).convert('RGB')
        
        # Create a mask where every pixel is the label class
        # This turns classification into a segmentation task (semantic segmentation of the whole scene)
        w, h = img.size
        mask = np.full((h, w), label, dtype=np.uint8)
        mask = Image.fromarray(mask)

        if self.transform:
            # Apply transforms if any
            pass

        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(np.array(mask)).long()
        
        return img, mask
