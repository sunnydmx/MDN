"""Read user-supplied metadata and OCT images; no study data are bundled."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


METADATA_FEATURES = ["Age", "Gender_Code", "Axial", "VA"]
RF_FEATURES = ["Stage", "Age", "VA", "Axial"]


def image_transform():
    # Preserve the original resize/ToTensor pipeline, without normalization.
    return transforms.Compose([transforms.Resize((128, 256)), transforms.ToTensor()])


def read_metadata(path, image_dir):
    """Validate an Excel/CSV split and resolve its image paths."""
    path, image_dir = Path(path), Path(image_dir).resolve()
    id_types = {"ID": str, "Patient_ID": str, "Eye_ID": str}
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=id_types)
    else:
        frame = pd.read_excel(path, dtype=id_types)
    required = ["ID", "Age", "Gender", "Axial", "VA", "Stage", "Recommendation"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError(f"{path}: metadata must be nonempty with no missing required values")
    frame = frame.copy().reset_index(drop=True)
    frame["ID"] = frame["ID"].str.strip()
    if frame["ID"].eq("").any():
        raise ValueError(f"{path}: ID must not be empty")
    for column in ["Age", "Axial", "VA", "Stage", "Recommendation"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: {column} must contain finite numeric values")
    for column, classes in [("Stage", range(5)), ("Recommendation", range(3))]:
        if not frame[column].isin(classes).all():
            raise ValueError(f"{path}: {column} must be integer codes in {list(classes)}")
        frame[column] = frame[column].astype(int)
    frame["Gender_Code"] = frame["Gender"].astype(str).str.strip().str.lower().map(
        {"male": 1, "female": 0}
    )
    if frame["Gender_Code"].isna().any():
        raise ValueError(f"{path}: Gender must be Male or Female")

    explicit_ids = {"Patient_ID", "Eye_ID"}.intersection(frame.columns)
    if explicit_ids and len(explicit_ids) != 2:
        raise ValueError(f"{path}: supply both Patient_ID and Eye_ID, or neither")
    if explicit_ids:
        for column in ["Patient_ID", "Eye_ID"]:
            if frame[column].isna().any():
                raise ValueError(f"{path}: {column} must not be missing")
            frame[column] = frame[column].astype(str).str.strip()
            if frame[column].eq("").any():
                raise ValueError(f"{path}: {column} must not be empty")
    else:
        # Legacy ID = one scan-prefix character + patient ID + OD/OS.
        if not frame["ID"].str.fullmatch(r".+.+(?:OD|OS)").all():
            raise ValueError(f"{path}: legacy ID must be <scan prefix><patient ID><OD|OS>; "
                             "otherwise provide explicit Patient_ID and Eye_ID columns")
        frame["Eye_ID"] = frame["ID"].str[1:]
        frame["Patient_ID"] = frame["Eye_ID"].str[:-2]
    if frame.groupby("Eye_ID")["Patient_ID"].nunique().gt(1).any():
        raise ValueError(f"{path}: each Eye_ID must belong to exactly one Patient_ID")

    if "Image_Filename" not in frame:
        frame["Image_Filename"] = [
            f"STAGE_{stage}_ID_{identifier}.png"
            for stage, identifier in zip(frame["Stage"], frame["ID"])
        ]
    if frame["Image_Filename"].isna().any():
        raise ValueError(f"{path}: Image_Filename must not be missing")
    image_paths = []
    for row in frame.itertuples(index=False):
        image_path = (image_dir / str(row.Stage) / str(row.Image_Filename)).resolve()
        if not image_path.is_relative_to(image_dir):
            raise ValueError(f"{path}: image path must stay inside the split image directory")
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image_paths.append(str(image_path))
    frame["Image_Path"] = image_paths
    if frame["Image_Path"].duplicated().any():
        raise ValueError(f"{path}: the same image appears more than once")
    return frame


def validate_split(train_frame, test_frame):
    """Prevent patient or image overlap between the supplied fixed splits."""
    for column in ["Patient_ID", "Image_Path"]:
        overlap = set(train_frame[column]) & set(test_frame[column])
        if overlap:
            raise ValueError(f"Train/test overlap in {column}: {len(overlap)} shared entries")


class CustomMedicalDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        self.transform = image_transform()
        self.metadata = self.frame[METADATA_FEATURES].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["Image_Path"]) as source:
            image = self.transform(source.convert("RGB"))
        return image, torch.from_numpy(self.metadata[index]), int(row["Stage"]), index
