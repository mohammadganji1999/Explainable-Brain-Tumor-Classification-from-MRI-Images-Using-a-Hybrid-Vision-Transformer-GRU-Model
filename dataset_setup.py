%%writefile dataset_setup.py


import os
import shutil
import kagglehub
import numpy as np

def download_and_organize_dataset():

    try:
        path = kagglehub.dataset_download("navoneel/brain-mri-images-for-brain-tumor-detection")
        print(f"Dataset downloaded to: {path}")
    except Exception as e:
        print(f"Error downloading: {e}")
        print("Trying alternative dataset...")
        path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
        print(f"Alternative dataset downloaded to: {path}")


    yes_path = None
    no_path = None

    for root, dirs, files in os.walk(path):
        if 'yes' in dirs:
            yes_path = os.path.join(root, 'yes')
        if 'no' in dirs:
            no_path = os.path.join(root, 'no')

    if not yes_path or not no_path:
    
        for root, dirs, files in os.walk(path):
            if 'Tumor' in dirs:
                yes_path = os.path.join(root, 'Tumor')
            if 'Normal' in dirs:
                no_path = os.path.join(root, 'Normal')
            if 'glioma' in dirs or 'meningioma' in dirs or 'pituitary' in dirs:
         
                tumor_path = os.path.join(root, 'Tumor')
                os.makedirs(tumor_path, exist_ok=True)
                for tumor_class in ['glioma', 'meningioma', 'pituitary']:
                    class_path = os.path.join(root, tumor_class)
                    if os.path.exists(class_path):
                        for img in os.listdir(class_path):
                            shutil.copy2(os.path.join(class_path, img),
                                       os.path.join(tumor_path, f"{tumor_class}_{img}"))
                yes_path = tumor_path

            if 'notumor' in dirs:
                no_path = os.path.join(root, 'notumor')

    if not yes_path or not no_path:
        raise ValueError("Could not find tumor/normal folders in dataset")

    print(f"\nFound:")
    print(f"  Tumor folder: {yes_path}")
    print(f"  Normal folder: {no_path}")

    tumor_images = [f for f in os.listdir(yes_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    normal_images = [f for f in os.listdir(no_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f"\nImage counts:")
    print(f"  Tumor: {len(tumor_images)}")
    print(f"  Normal: {len(normal_images)}")
    print(f"  Total: {len(tumor_images) + len(normal_images)}")

    organized_path = '/content/brain_tumor_organized'
    os.makedirs(organized_path, exist_ok=True)

    tumor_dest = os.path.join(organized_path, 'Tumor')
    normal_dest = os.path.join(organized_path, 'Normal')
    os.makedirs(tumor_dest, exist_ok=True)
    os.makedirs(normal_dest, exist_ok=True)

    print("\n Copying tumor images...")
    for i, img_file in enumerate(tumor_images[:1000]):  
        src = os.path.join(yes_path, img_file)
        dst = os.path.join(tumor_dest, f"tumor_{img_file}")
        shutil.copy2(src, dst)
        if i < 3:
            print(f"  Copied: {img_file}")

    normal_limit = min(len(normal_images), len(tumor_images))
    print(f"\n Copying {normal_limit} normal images...")
    for i, img_file in enumerate(normal_images[:normal_limit]):
        src = os.path.join(no_path, img_file)
        dst = os.path.join(normal_dest, f"normal_{img_file}")
        shutil.copy2(src, dst)
        if i < 3:
            print(f"  Copied: {img_file}")

    print(f"\nDataset organized at: {organized_path}")
    print(f"   Tumor: {len(tumor_images[:1000])} images")
    print(f"   Normal: {normal_limit} images")

    return organized_path

if __name__ == "__main__":
    dataset_root = download_and_organize_dataset()
    print(f"\nUse this path as dataset_root: {dataset_root}")

print("dataset_setup.py created successfully!")