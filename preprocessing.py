%%writefile preprocessing.py

import os
import numpy as np
import cv2
import random
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class BrainTumorDataset(Dataset):


    def __init__(self, root_dir, is_train=True, target_size=(224, 224)):
        self.root_dir = root_dir
        self.target_size = target_size
        self.is_train = is_train

        self.image_paths = []
        self.labels = []

        tumor_dir = os.path.join(root_dir, 'Tumor')
        normal_dir = os.path.join(root_dir, 'Normal')

        if os.path.exists(tumor_dir):
            for img_name in os.listdir(tumor_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(tumor_dir, img_name))
                    self.labels.append(1)

        if os.path.exists(normal_dir):
            for img_name in os.listdir(normal_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(normal_dir, img_name))
                    self.labels.append(0)

    def _load_and_preprocess(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")


        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.GaussianBlur(img, (3, 3), 0)

        img = cv2.resize(img, self.target_size)

        img = img.astype(np.float32) / 255.0

        return img

    def _augment_image(self, img):
        if random.random() > 0.5:
            angle = random.uniform(-20, 20)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h))

        if random.random() > 0.5:
            img = cv2.flip(img, 1)

        if random.random() > 0.3:
            zoom_factor = random.uniform(0.9, 1.1)
            h, w = img.shape[:2]
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            img_zoomed = cv2.resize(img, (new_w, new_h))

            if zoom_factor < 1:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                img = cv2.copyMakeBorder(
                    img_zoomed,
                    pad_h, h - new_h - pad_h,
                    pad_w, w - new_w - pad_w,
                    cv2.BORDER_CONSTANT,
                    value=0
                )
            else:
                start_h = random.randint(0, new_h - h)
                start_w = random.randint(0, new_w - w)
                img = img_zoomed[start_h:start_h+h, start_w:start_w+w]

        return img

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        img = self._load_and_preprocess(image_path)

        if self.is_train and label == 1 and random.random() > 0.3:
            img = self._augment_image(img)

        img = torch.from_numpy(img).float().permute(2, 0, 1)

        return img, torch.tensor(label).long()


def create_data_loaders(root_dir, batch_size=16, val_split=0.1, test_split=0.1, seed=42):


    full_dataset = BrainTumorDataset(root_dir, is_train=False)

    total_size = len(full_dataset)
    test_size = int(total_size * test_split)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size - test_size

    g = torch.Generator().manual_seed(seed)
    train_subset, val_subset, test_subset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=g
    )


    train_dataset = BrainTumorDataset(root_dir, is_train=True)
    val_dataset = BrainTumorDataset(root_dir, is_train=False)
    test_dataset = BrainTumorDataset(root_dir, is_train=False)

    train_dataset.image_paths = [full_dataset.image_paths[i] for i in train_subset.indices]
    train_dataset.labels      = [full_dataset.labels[i] for i in train_subset.indices]

    val_dataset.image_paths = [full_dataset.image_paths[i] for i in val_subset.indices]
    val_dataset.labels      = [full_dataset.labels[i] for i in val_subset.indices]

    test_dataset.image_paths = [full_dataset.image_paths[i] for i in test_subset.indices]
    test_dataset.labels      = [full_dataset.labels[i] for i in test_subset.indices]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"\n Data split complete:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Validation: {len(val_dataset)} images")
    print(f"  Test: {len(test_dataset)} images")

    return train_loader, val_loader, test_loader
