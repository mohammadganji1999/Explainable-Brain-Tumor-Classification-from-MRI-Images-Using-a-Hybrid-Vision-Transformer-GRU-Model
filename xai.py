%%writefile xai.py


import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn.functional as F

try:
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
    from skimage.color import gray2rgb, rgb2gray
    LIME_AVAILABLE = True
    print("LIME imported successfully")
except ImportError:
    print("LIME not installed")
    LIME_AVAILABLE = False


class XAIExplainer:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def get_attention_map_vit(self, image_tensor):
        self.model.eval()

        with torch.no_grad():
            vit_features = self.model.vit(image_tensor.unsqueeze(0).to(self.device))

            attn_scores = torch.norm(vit_features, dim=-1).squeeze().cpu().numpy()

            grid_size = 224 // 8
            attn_map = attn_scores.reshape(grid_size, grid_size)

            attn_map = cv2.resize(attn_map, (224, 224))

            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

            attn_map = np.power(attn_map, 0.7)  

            return attn_map

    def get_lime_explanation(self, image_tensor, label, num_features=3):

        if not LIME_AVAILABLE:
            return None, None, []

        self.model.eval()

        try:
            img_np = image_tensor.permute(1, 2, 0).cpu().numpy()

            if img_np.max() <= 1.0:
                img_np_lime = img_np.copy()
            else:
                img_np_lime = img_np / 255.0

            def batch_predict(images):
                self.model.eval()
                batch = []
                for img in images:
                    if img.max() > 1.0:
                        img = img / 255.0

                    if len(img.shape) == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

                    img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
                    batch.append(img_tensor)

                if batch:
                    batch_tensor = torch.cat(batch, dim=0).to(self.device)
                    with torch.no_grad():
                        outputs = self.model(batch_tensor)
                        probs = torch.softmax(outputs, dim=1)
                    return probs.cpu().numpy()
                return np.array([])

            explainer = lime_image.LimeImageExplainer()

            explanation = explainer.explain_instance(
                img_np_lime,
                batch_predict,
                top_labels=2,
                hide_color=0,
                num_samples=500,
                random_seed=42
            )

            temp, mask = explanation.get_image_and_mask(
                label,
                positive_only=False,
                num_features=num_features,
                hide_rest=False
            )

            lime_img = mark_boundaries(temp, mask)


            top_features = []
            if hasattr(explanation, 'local_exp') and label in explanation.local_exp:
                features = explanation.local_exp[label]
                features = sorted(features, key=lambda x: abs(x[1]), reverse=True)
                top_features = features[:num_features]

            return lime_img, mask, top_features

        except Exception as e:
            print(f"LIME error: {e}")
            return None, None, []

    def get_gradcam_explanation(self, image_tensor, label):

        was_training = self.model.training
        self.model.train()

        try:
            img = image_tensor.unsqueeze(0).to(self.device)
            img.requires_grad = True

            output = self.model(img)

            self.model.zero_grad()

            target = output[0, label]
            target.backward(retain_graph=False)

            if img.grad is not None:
                gradients = img.grad[0].cpu().numpy()

                if len(gradients.shape) == 3:
                    saliency = np.mean(np.abs(gradients), axis=0)
                else:
                    saliency = gradients

                saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

                saliency = np.power(saliency, 0.5)  

                return saliency
            return None

        except Exception as e:
            print(f"Grad-CAM error: {e}")
            return None
        finally:
            if not was_training:
                self.model.eval()

    def visualize_xai_grid(self, images, labels, background_loader, save_path='xai_grid.png'):

        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle("XAI Analysis", fontsize=16, y=0.98)

        col_titles = ["Original MRI", "Attention Map", "LIME (Top 3)", "Grad-CAM"]
        for col, title in enumerate(col_titles):
            axes[0, col].set_title(title, fontsize=14, fontweight='bold')

        for i in range(3):
            img_tensor = images[i]
            label = labels[i].item()
            img_np = img_tensor.permute(1, 2, 0).cpu().numpy()

            axes[i, 0].imshow(img_np)
            axes[i, 0].set_ylabel(f"Sample {i+1}\n({'Tumor' if label==1 else 'Normal'})",
                                 fontsize=12, fontweight='bold')
            axes[i, 0].axis('off')

            attn_map = self.get_attention_map_vit(img_tensor)
            axes[i, 1].imshow(img_np)
            im1 = axes[i, 1].imshow(attn_map, cmap='jet', alpha=0.6)
            axes[i, 1].axis('off')
            plt.colorbar(im1, ax=axes[i, 1], fraction=0.046, pad=0.04)

            lime_img, _, top_features = self.get_lime_explanation(img_tensor, label, num_features=3)
            if lime_img is not None:
                axes[i, 2].imshow(lime_img)

                text = "Top 3:\n"
                for j, (_, w) in enumerate(top_features):
                    if w > 0:
                        text += f"✓ {j+1}: +{w:.3f}\n"
                    else:
                        text += f"✗ {j+1}: {w:.3f}\n"
                axes[i, 2].text(0.02, 0.98, text, transform=axes[i, 2].transAxes,
                              verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            else:
                axes[i, 2].text(0.5, 0.5, "LIME Failed", ha='center', va='center')
            axes[i, 2].axis('off')

            # Grad-CAM
            gradcam = self.get_gradcam_explanation(img_tensor, label)
            if gradcam is not None:
                axes[i, 3].imshow(img_np)
                im3 = axes[i, 3].imshow(gradcam, cmap='jet', alpha=0.6, vmin=0, vmax=1)
                axes[i, 3].axis('off')
                plt.colorbar(im3, ax=axes[i, 3], fraction=0.046, pad=0.04)
            else:
                axes[i, 3].text(0.5, 0.5, "Grad-CAM Failed", ha='center', va='center')
                axes[i, 3].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        return fig

print("xai.py created with fixed visualizations!")