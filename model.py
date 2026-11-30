"""Maculoschisis-DenseNet: the image/metadata model used by MDN."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class MultiModalDenseNet(nn.Module):
    """Fuse DenseNet161 features with a 128-dimensional metadata embedding.

    Metadata order: Age, Gender (Male=1, Female=0), Axial, VA.
    Layer names match the original research script's state dictionary.
    """

    def __init__(self, num_classes=5, patient_info_dim=4, embedding_dim=128,
                 pretrained=True):
        super().__init__()
        weights = models.DenseNet161_Weights.DEFAULT if pretrained else None
        self.densenet = models.densenet161(weights=weights)
        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Identity()
        self.patient_info_fc = nn.Linear(patient_info_dim, embedding_dim)
        self.stage_classifier = nn.Linear(num_ftrs + embedding_dim, num_classes)

    def forward(self, x, patient_info):
        features = self.densenet.features(x)
        features = F.relu(features, inplace=True)
        features = F.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        patient_embedding = F.relu(self.patient_info_fc(patient_info))
        combined_features = torch.cat([features, patient_embedding], dim=1)
        return self.stage_classifier(combined_features)


def resolve_device(name="auto"):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device does not exist: {name}")
    return device


def load_artifacts(checkpoint_dir, device):
    """Load a locally trained neural network and its random forest."""
    from pathlib import Path
    import joblib

    checkpoint_dir = Path(checkpoint_dir)
    model = MultiModalDenseNet(pretrained=False).to(device)
    state = torch.load(checkpoint_dir / "eye_densenet_model.pth",
                       map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    forest = joblib.load(checkpoint_dir / "recommendation_rf.joblib")
    return model, forest
