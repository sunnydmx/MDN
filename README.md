# Maculoschisis-DenseNet (MDN)

Code accompanying **AI-Assisted Maculoschisis Progress Stage Classification and
Treatment Decision in High Myopia**.

MDN integrates OCT images and clinical metadata to predict five maculoschisis
stages and three treatment decisions.

## Model

1. A DenseNet161 backbone extracts OCT image features.
2. Age, gender, axial length, and visual acuity are mapped to a 128-dimensional
   embedding through a linear layer and ReLU.
3. The image features and metadata embedding are concatenated and passed to a
   linear classifier to predict stages 0–4.
4. A random forest with 50 trees predicts treatment decisions from
   `[Stage, Age, VA, Axial]`. Labeled stages are used to train the random forest;
   DenseNet's predicted stages are used during inference.

| Stage | Description |
|---|---|
| 0 | High myopia without maculoschisis |
| 1 | Extrafoveal macular retinoschisis |
| 2 | Foveal-involving schisis with extrafoveal extension |
| 3 | Full-thickness schisis extending across the entire macula |
| 4 | Full macular schisis with macular detachment, or foveal schisis with a lamellar/full-thickness hole |

| Treatment code | Decision |
|---|---|
| 0 | Routine follow-up |
| 1 | High-risk monitoring |
| 2 | Urgent referral |

## Files

```text
MDN/
├── RF_densenet161_patient_with_rec_pre_stage.py  # Training and evaluation entry point
├── model.py                                    # DenseNet161 and metadata fusion
├── data.py                                     # Dataset loading and validation
├── predict.py                                  # Single-image inference
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Use Python 3.10 or later. Run the following commands inside this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

Validate the supplied data before training:

```bash
python RF_densenet161_patient_with_rec_pre_stage.py \
  --data-dir /path/to/dataset --check-data
```

Train the image model, fit the random forest, and evaluate the test set:

```bash
python RF_densenet161_patient_with_rec_pre_stage.py \
  --data-dir /path/to/dataset \
  --output-dir outputs/run_seed42 \
  --device auto \
  --seed 42
```

## Evaluation and outputs

Evaluate saved artifacts without retraining:

```bash
python RF_densenet161_patient_with_rec_pre_stage.py \
  --data-dir /path/to/dataset \
  --evaluate-only --checkpoint-dir outputs/run_seed42 \
  --output-dir outputs/evaluation_seed42
```

## Tests

Run the tests from this directory after installing the dependencies:

```bash
python -m unittest discover -s tests -v
```
# MDN
