"""Image-, eye- and patient-level aggregation, metrics and plots."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve,
)


def aggregate_predictions(frame, group_column):
    """Select the largest predicted code and its strongest supporting image."""
    records = []
    for identifier, group in frame.groupby(group_column, sort=False):
        record = {group_column: identifier, "Patient_ID": group["Patient_ID"].iloc[0]}
        for task, count in [("Stage", 5), ("Recommendation", 3)]:
            predicted = int(group[f"Predicted_{task}"].max())
            candidates = group[group[f"Predicted_{task}"] == predicted]
            best = candidates.loc[candidates[f"{task}_Selection_Score"].idxmax()]
            record[task] = int(group[task].max())
            record[f"Predicted_{task}"] = predicted
            record[f"{task}_Selection_Score"] = float(best[f"{task}_Selection_Score"])
            for code in range(count):
                record[f"{task}_Probability_{code}"] = float(best[f"{task}_Probability_{code}"])
        records.append(record)
    return pd.DataFrame(records)


def task_metrics(frame, task, count, prefix):
    truth = frame[task].to_numpy(dtype=int)
    predicted = frame[f"Predicted_{task}"].to_numpy(dtype=int)
    probs = frame[[f"{task}_Probability_{i}" for i in range(count)]].to_numpy()
    labels = list(range(count))
    cm = confusion_matrix(truth, predicted, labels=labels)
    per_class = []
    fig, ax = plt.subplots(figsize=(6, 5))
    for code in labels:
        tp = int(cm[code, code])
        fn = int(cm[code].sum() - tp)
        fp = int(cm[:, code].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        binary_truth = truth == code
        has_both = binary_truth.any() and (~binary_truth).any()
        auc_value = float(roc_auc_score(binary_truth, probs[:, code])) if has_both else None
        per_class.append({
            "class": code, "support": tp + fn,
            "accuracy_one_vs_rest": (tp + tn) / len(truth),
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "auc": auc_value,
        })
        if has_both:
            fpr, tpr, _ = roc_curve(binary_truth, probs[:, code])
            ax.plot(fpr, tpr, label=f"Class {code} (AUC={auc_value:.4f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=prefix.name)
    if any(entry["auc"] is not None for entry in per_class):
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(str(prefix) + "_roc.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    display = ax.imshow(cm, cmap="Blues")
    fig.colorbar(display, ax=ax)
    for i in labels:
        for j in labels:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=labels, yticks=labels, xlabel="Predicted", ylabel="True", title=prefix.name)
    fig.tight_layout()
    fig.savefig(str(prefix) + "_confusion_matrix.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(per_class).to_csv(str(prefix) + "_per_class.csv", index=False)

    def macro(key):
        values = [entry[key] for entry in per_class]
        return float(np.mean(values)) if all(value is not None for value in values) else None

    return {
        "n": len(truth), "accuracy": float(accuracy_score(truth, predicted)),
        "sensitivity_macro": macro("sensitivity"),
        "specificity_macro": macro("specificity"),
        "f1_macro": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "auc_macro_ovr": macro("auc"), "per_class": per_class,
    }


def evaluate_predictions(frame, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eyes = aggregate_predictions(frame, "Eye_ID")
    patients = aggregate_predictions(eyes, "Patient_ID")
    metrics = {}
    for level, predictions in [("image", frame), ("eye", eyes), ("patient", patients)]:
        columns = [column for column in predictions if column in ["ID", "Eye_ID", "Patient_ID", "Image_Filename",
                   "Stage", "Recommendation", "Predicted_Stage", "Predicted_Recommendation"]
                   or "_Probability_" in column]
        predictions[columns].to_csv(output_dir / f"{level}_level_results.csv", index=False)
        for task, count in [("Stage", 5), ("Recommendation", 3)]:
            name = f"{level}_{task.lower()}"
            metrics[name] = task_metrics(predictions, task, count, output_dir / name)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics
