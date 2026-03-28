# Membership Inference Attack (MIA)

A PyTorch + scikit-learn project that trains a **membership inference attack** against a fixed **ResNet-18** classifier: predict whether a sample was part of the victim model’s training set from model outputs and input gradients. Originally developed as a **trustworthy ML / privacy** assignment; kept here as a portfolio piece.

## Problem

Given a **target model** (weights provided) and a **public** set of images with **known membership labels**, learn a secondary classifier that outputs a membership score for **held-out** images. Evaluation emphasizes **ROC-AUC** and **TPR at FPR = 0.05** (strict false-positive budget).

## Approach (summary)

| Stage | Method |
|--------|--------|
| Victim model | ResNet-18, 44-class head, frozen checkpoint |
| Features | Loss, margin, true-class logit, **input gradient L2 norm**, confidence, entropy, correctness, prob. statistics, top-k probs |
| Selection | Top **7** features by absolute Pearson correlation with membership |
| Attack model | **XGBoost** + **isotonic** `CalibratedClassifierCV` |
| Validation | Stratified **5-fold** CV; metrics: AUC, TPR@FPR=0.05 |

**Experiments that did not make the final cut:** logistic regression and random forest baselines, LR+XGBoost voting ensembles, and augmentation-consistency (“robustness”) features—tree-based models and calibration mattered more than extra noise-based signals.

## Results

Reported on the course leaderboard:

| Metric | Value |
|--------|--------|
| ROC-AUC | **0.644** |
| TPR @ FPR = 0.05 | **0.081** |

## Repository layout

| Path | Description |
|------|----------------|
| `train_membership_inference.py` | End-to-end pipeline: features → train attack → predict on private data → CSV + joblib artifacts |
| `victim_model_resnet18.pt` | Victim ResNet-18 weights (44 classes) |
| `dataset_public.pt` / `dataset_private.pt` | Public (labeled) and private (unlabeled) image datasets — **Git LFS** |
| `public_features_sample.csv` | Optional tabular snapshot (simpler features + membership) for quick inspection |
| `requirements.txt` | Python dependencies |
| `submit_predictions.py` | **Optional** HTTP submit helper (`MIA_SUBMIT_URL` / `MIA_SUBMIT_TOKEN`) |
| `LICENSE` | MIT License (this repository’s original code and docs) |

Large binaries use **Git LFS** (see `.gitattributes`). After clone, run `git lfs pull` if `.pt` files are missing.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Run

Train the attack and generate predictions (default output: `membership_predictions.csv`):

```bash
python train_membership_inference.py
```

Artifacts written next to the script: `mia_attack_model.pkl`, `mia_feature_scaler.pkl`, `mia_selected_feature_names.pkl`.

<!-- ## Optional: course-style submission

If you still have access to a grading server, use `submit_predictions.py` with your CSV (default `membership_predictions.csv`) and set `MIA_SUBMIT_URL` and `MIA_SUBMIT_TOKEN` in the environment (never commit tokens). -->

<!-- ## License

Specify a license if you open-source this repo (e.g. MIT). Course datasets and checkpoints may have separate terms—check your course policy before redistribution. -->
