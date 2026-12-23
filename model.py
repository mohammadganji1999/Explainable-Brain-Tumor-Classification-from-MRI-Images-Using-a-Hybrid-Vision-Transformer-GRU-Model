%%writefile model.py

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math

class PatchEmbedding(nn.Module):

    def __init__(self, img_size=224, patch_size=8, in_channels=3, embed_dim=64):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  

        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  
        x = x.flatten(2)  
        x = x.transpose(1, 2)  
        return x


class ViTEncoder(nn.Module):
   
    def __init__(self, img_size=224, patch_size=8, in_channels=3,
                 embed_dim=64, num_heads=4, num_layers=8, dropout=0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        encoder_layer = TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        x = self.patch_embed(x)  
        x = x + self.pos_embed
        x = self.dropout(x)
        x = self.transformer(x)  
        x = self.norm(x)

        return x  


class ViT_GRU_Hybrid(nn.Module):


    def __init__(self, num_classes=2, img_size=224, patch_size=8, in_channels=3,
                 embed_dim=64, num_heads=4, num_layers=8, gru_hidden=1024, dropout=0.5):
        super().__init__()

        self.vit = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout/2
        )

        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout/2),
            nn.Linear(256, num_classes)
        )

        self.attention_weights = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        vit_features = self.vit(x)  

        _, hidden = self.gru(vit_features)  

        last_hidden = hidden[-1]  

        out = self.classifier(last_hidden)  

        return out

    def get_features(self, x):
        vit_features = self.vit(x)
        return vit_features

print("model.py created successfully!")