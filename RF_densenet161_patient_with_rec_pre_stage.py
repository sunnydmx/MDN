"""Train and evaluate Maculoschisis-DenseNet (MDN)."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import random


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing train/, test/ and split metadata")
    parser.add_argument("--train-metadata", type=Path,
                        help="Training Excel/CSV; default: DATA_DIR/train.xlsx")
    parser.add_argument("--test-metadata", type=Path,
                        help="Test Excel/CSV; default: DATA_DIR/ptest.xlsx")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run's artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42, help="Neural-network initialization/shuffle seed")
    parser.add_argument("--rf-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, etc.")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Initialize DenseNet161 without downloading ImageNet weights")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Directory with eye_densenet_model.pth and recommendation_rf.joblib")
    parser.add_argument("--check-data", action="store_true",
                        help="Validate metadata, image paths and split separation, then exit")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or args.lr <= 0:
        parser.error("epochs/batch-size/lr must be positive; num-workers must be nonnegative")
    if not 0 <= args.seed < 2**32 or not 0 <= args.rf_seed < 2**32:
        parser.error("seed and rf-seed must be between 0 and 2**32-1")
    if args.evaluate_only and args.checkpoint_dir is None:
        parser.error("--evaluate-only requires --checkpoint-dir")
    return args


def seed_worker(worker_id):
    import numpy as np
    import torch

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def main():
    args = parse_args()
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from torch.utils.data import DataLoader

    from data import CustomMedicalDataset, RF_FEATURES, read_metadata, validate_split
    from evaluation import evaluate_predictions
    from model import MultiModalDenseNet, load_artifacts, resolve_device

    test_metadata = args.test_metadata or args.data_dir / "test.xlsx"
    test_frame = read_metadata(test_metadata, args.data_dir / "test")
    train_frame = None
    if not args.evaluate_only:
        train_metadata = args.train_metadata or args.data_dir / "train.xlsx"
        train_frame = read_metadata(train_metadata, args.data_dir / "train")
        validate_split(train_frame, test_frame)
        print(f"Training: {len(train_frame)} images / {train_frame.Patient_ID.nunique()} patients")
    print(f"Test: {len(test_frame)} images / {test_frame.Patient_ID.nunique()} patients")
    if args.check_data:
        print("Data validation passed.")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = resolve_device(args.device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.output_dir or Path("outputs") / f"mdn_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({"device_resolved": str(device), "embedding_dim": 128,
                   "image_size": [128, 256], "momentum": 0.9,
                   "rf_n_estimators": 50, "rf_features": RF_FEATURES,
                   "checkpoint_selection": "final_epoch", "python": platform.python_version()})
    config["package_versions"] = {}
    for name in ["torch", "torchvision", "numpy", "pandas", "scikit-learn", "joblib",
                 "matplotlib", "Pillow", "openpyxl"]:
        try:
            config["package_versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            config["package_versions"][name] = None
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}; output directory: {output_dir}")
    loader_options = {"batch_size": args.batch_size, "num_workers": args.num_workers,
                      "worker_init_fn": seed_worker, "pin_memory": device.type == "cuda"}

    if args.evaluate_only:
        model, forest = load_artifacts(args.checkpoint_dir, device)
    else:
        model = MultiModalDenseNet(pretrained=not args.no_pretrained).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
        criterion = torch.nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(CustomMedicalDataset(train_frame), shuffle=True,
                                  generator=generator, **loader_options)
        history = []
        for epoch in range(args.epochs):
            model.train()
            loss_sum = 0.0
            correct = 0
            total = 0
            for images, metadata, labels, _ in train_loader:
                images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images, metadata)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
                total += len(labels)
                correct += int((logits.argmax(1) == labels).sum().item())
            entry = {"epoch": epoch + 1, "loss": loss_sum / len(train_loader), "accuracy": correct / total}
            history.append(entry)
            print(f"Epoch {epoch + 1:02d}/{args.epochs}: loss={entry['loss']:.5f}, accuracy={entry['accuracy']:.5f}",
                  flush=True)
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key in zip(axes, ["loss", "accuracy"]):
            ax.plot(range(1, args.epochs + 1), [item[key] for item in history])
            ax.set(xlabel="Epoch", ylabel=key.capitalize())
            ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_dir / "acc_loss_epoch.png", dpi=200)
        plt.close(fig)

        # Fit the treatment classifier on labeled training stages and clinical metadata.
        forest = RandomForestClassifier(n_estimators=50, random_state=args.rf_seed)
        forest.fit(train_frame[RF_FEATURES].to_numpy(dtype=np.float32),
                   train_frame["Recommendation"].to_numpy(dtype=int))
        torch.save(model.state_dict(), output_dir / "eye_densenet_model.pth")
        joblib.dump(forest, output_dir / "recommendation_rf.joblib")

    model.eval()
    test_loader = DataLoader(CustomMedicalDataset(test_frame), shuffle=False, **loader_options)
    stage_logits, stage_probabilities = [], []
    with torch.inference_mode():
        for images, metadata, _, _ in test_loader:
            logits = model(images.to(device), metadata.to(device))
            stage_logits.append(logits.cpu().numpy())
            stage_probabilities.append(logits.softmax(1).cpu().numpy())
    logits = np.concatenate(stage_logits)
    probs = np.concatenate(stage_probabilities)
    stage_predictions = logits.argmax(1)
    features = test_frame[RF_FEATURES].to_numpy(dtype=np.float32)
    features[:, 0] = stage_predictions
    rf_raw = forest.predict_proba(features)
    rec_probs = np.zeros((len(test_frame), 3), dtype=float)
    rec_probs[:, forest.classes_.astype(int)] = rf_raw
    rec_predictions = rec_probs.argmax(1)
    predictions = test_frame.copy()
    predictions["Predicted_Stage"] = stage_predictions
    predictions["Predicted_Recommendation"] = rec_predictions
    predictions["Stage_Selection_Score"] = logits[np.arange(len(logits)), stage_predictions]
    predictions["Recommendation_Selection_Score"] = rec_probs[np.arange(len(rec_probs)), rec_predictions]
    for task, values in [("Stage", probs), ("Recommendation", rec_probs)]:
        for code in range(values.shape[1]):
            predictions[f"{task}_Probability_{code}"] = values[:, code]
    metrics = evaluate_predictions(predictions, output_dir)
    for task in ["image_stage", "eye_stage", "patient_recommendation"]:
        print(f"{task}: accuracy={metrics[task]['accuracy']:.4f}, f1={metrics[task]['f1_macro']:.4f}")
    print(f"Finished. Artifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
