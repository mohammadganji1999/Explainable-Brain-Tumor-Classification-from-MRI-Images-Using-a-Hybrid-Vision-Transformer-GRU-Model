# Cell 8: Main execution
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt


sys.path.append('/content')


try:
    from preprocessing import create_data_loaders
    from model import ViT_GRU_Hybrid
    from train import train_model
    from evaluate import evaluate_model, print_metrics, plot_confusion_matrix, plot_roc_curve, plot_training_curves
    from xai import XAIExplainer
    from dataset_setup import download_and_organize_dataset
    print("All modules imported successfully!")
except Exception as e:
    print(f"Import error: {e}")
    print("Current directory contents:")
    !ls -la *.py


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")


dataset_root = download_and_organize_dataset()


print("Creating data loaders:")
train_loader, val_loader, test_loader = create_data_loaders(
    root_dir=dataset_root,
    batch_size=16,
    val_split=0.1,
    test_split=0.1
)


sample_images, sample_labels = next(iter(train_loader))
print(f"\nSample batch shape: {sample_images.shape}")


print("Initializing model:")
model = ViT_GRU_Hybrid(
    num_classes=2,
    img_size=224,
    patch_size=8,
    embed_dim=64,
    num_heads=4,
    num_layers=8,
    gru_hidden=1024,
    dropout=0.5
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")


with torch.no_grad():
    test_output = model(sample_images.to(device))
    print(f"Output shape: {test_output.shape}")


print("Training model:")
model, history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device,
    num_epochs=35  
)


print("Plotting training curves:")
plot_training_curves(history, save_path='/content/training_curves.png')

print("Evaluating on test set:")
predictions, true_labels, probabilities = evaluate_model(model, test_loader, device)
accuracy, precision, recall, f1 = print_metrics(true_labels, predictions, probabilities)

plot_confusion_matrix(true_labels, predictions, save_path='/content/confusion_matrix.png')

roc_auc = plot_roc_curve(true_labels, probabilities, save_path='/content/roc_curve.png')


print("Generating XAI visualizations:")
explainer = XAIExplainer(model, device)

xai_images, xai_labels = next(iter(test_loader))
xai_images = xai_images[4:7]
xai_labels = xai_labels[4:7]

fig = explainer.visualize_xai_grid(
    images=xai_images,
    labels=xai_labels,
    background_loader=train_loader,
    save_path='/content/xai_analysis.png'
)


print("Saving results:")
torch.save({
    'model_state_dict': model.state_dict(),
    'history': history,
    'test_accuracy': accuracy,
    'test_precision': precision,
    'test_recall': recall,
    'test_f1': f1,
    'auc_roc': roc_auc
}, '/content/vit_gru_model_final.pth')

with open('/content/results_summary.txt', 'w') as f:
    f.write("="*60 + "\n")
    f.write("ViT-GRU Hybrid Model Results\n")
    f.write("="*60 + "\n\n")
    f.write(f"Test Accuracy:  {accuracy*100:.2f}%\n")
    f.write(f"Test Precision: {precision*100:.2f}%\n")
    f.write(f"Test Recall:    {recall*100:.2f}%\n")
    f.write(f"Test F1-Score:  {f1*100:.2f}%\n")
    f.write(f"AUC-ROC:        {roc_auc*100:.2f}%\n")

print("\nAll done! Check the following files:")
print("  - /content/training_curves.png")
print("  - /content/confusion_matrix.png")
print("  - /content/roc_curve.png")
print("  - /content/xai_analysis.png")
print("  - /content/vit_gru_model_final.pth")
print("  - /content/results_summary.txt")