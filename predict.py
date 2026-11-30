"""Predict a stage and treatment decision for a single OCT image."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--gender", choices=["Male", "Female"], required=True)
    parser.add_argument("--axial", type=float, required=True, help="Axial length in mm")
    parser.add_argument("--va", type=float, required=True, help="Visual acuity in LogMAR")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from data import image_transform
    from model import load_artifacts, resolve_device

    values = [args.age, float(args.gender == "Male"), args.axial, args.va]
    if not np.isfinite(values).all():
        parser.error("clinical metadata must be finite numbers")
    device = resolve_device(args.device)
    model, forest = load_artifacts(args.checkpoint_dir, device)
    with Image.open(args.image) as source:
        image = image_transform()(source.convert("RGB")).unsqueeze(0).to(device)
    metadata = torch.tensor([values], dtype=torch.float32, device=device)
    with torch.inference_mode():
        stage_probs = model(image, metadata).softmax(1)[0].cpu().numpy()
    stage = int(stage_probs.argmax())
    features = np.array([[stage, args.age, args.va, args.axial]], dtype=np.float32)
    rec_probs = np.zeros(3, dtype=float)
    rec_probs[forest.classes_.astype(int)] = forest.predict_proba(features)[0]
    recommendation = int(rec_probs.argmax())
    names = ["Routine follow-up", "High-risk monitoring", "Urgent referral"]
    print(json.dumps({"stage": stage, "stage_probabilities": stage_probs.tolist(),
                      "recommendation": recommendation, "treatment": names[recommendation],
                      "recommendation_probabilities": rec_probs.tolist()}, indent=2))


if __name__ == "__main__":
    main()
