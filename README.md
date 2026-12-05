# Simpsons Character CNN Classifier

Image classification of **42 Simpsons characters** with convolutional neural networks in Keras/TensorFlow. The project compares a fully connected baseline, CNNs trained from scratch (with a one-factor-at-a-time hyperparameter study) and transfer learning, and ends with a per-class and visual error analysis.

**Result:** two CNNs trained from scratch reach **99.29 %** and **99.49 %** test accuracy. The README also explains why that number should be read with care (see [Limitations](#limitations)).

> The notebook and its plots are written in **Spanish**. This README is in English.

## Dataset

[The Simpsons Characters Data](https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset) by Alexandre Attia (Kaggle). The notebook downloads it automatically with `kagglehub`; the data is not stored in this repo.

- Training images: `simpsons_dataset/`, one folder per character. The downloaded version has **42 classes** and 20,933 images.
- Test images: the official `kaggle_simpson_testset/` (label in the file name).
- Split used (seed 42): 17,773 train / 3,160 validation (stratified 85/15) / 990 test.

Classes are heavily imbalanced: 1,909 training images for `homer_simpson` against 2 for `lionel_hutz` (ratio ≈ 950:1), and 12 classes have fewer than 50 training images.

![Class distribution](assets/class_distribution.png)

## Experiments

All models normalize inputs in their first layer. Training setup: sparse categorical cross-entropy, batch 32, up to 40 epochs, `EarlyStopping` on validation loss (patience 8, best weights restored), `ReduceLROnPlateau`. **All model selection is done on the validation set**; test accuracy is only recorded.

| Model | Description | Params | Input | Val acc | Test acc |
|---|---|---|---|---|---|
| M0 | Fully connected (MLP), no convolution | 6.4M | 64 | 10.66 % | 5.05 % |
| M1 | Simple CNN (3 conv blocks), no regularization | 2.2M | 64 | 78.73 % | 91.21 % |
| M2 | Deep CNN: 4 blocks of 2 convs, BatchNorm, Dropout, GlobalAvgPool | 1.25M | 64 | 94.53 % | 99.09 % |
| M3 | M2 + data augmentation + class weights | 1.25M | 64 | 10.76 % | 16.36 % |
| M4a | M2 with SGD (Nesterov), lr 1e-2 | 1.25M | 64 | 94.62 % | 99.09 % |
| M4b | M2 with Adam, lr 3e-4 | 1.25M | 64 | 93.29 % | 98.79 % |
| **M4c** | M2 with **128×128** images | 1.25M | 128 | **95.89 %** | 99.39 % |
| M4d | M2 with batch size 64 | 1.25M | 64 | 93.92 % | 98.99 % |
| **M4e** | M2 with **L2 regularization** (1e-4) | 1.25M | 64 | 94.78 % | 99.39 % |
| M5a | Transfer learning: MobileNetV2 (ImageNet), fine-tuned | 2.3M | 224 | 89.02 % | 94.14 % |
| M5b | Transfer learning: EfficientNetB0 (ImageNet), fine-tuned | 4.1M | 224 | 92.66 % | 96.26 % |

![Accuracy by experiment](assets/accuracy_by_experiment.png)

### Final models

The two best CNNs by validation accuracy (M4c and M4e) were **retrained from scratch** with their full training trace shown in the notebook:

| Model | Val acc | Test acc | Test errors |
|---|---|---|---|
| M4c_final (128×128) | 96.49 % | 99.29 % | 7 / 990 |
| M4e_final (64×64, L2) | 95.28 % | 99.49 % | 5 / 990 |

![M4c training curves](assets/m4c_training_curves.png)

## Findings

- **Convolution is essential.** The MLP has 5× more parameters than the deep CNN and only predicts the majority class: its validation accuracy (10.66 %) equals the share of Homer in validation.
- **Depth + regularization matter most.** Going from M1 to M2 raises validation accuracy from 78.7 % to 94.5 % with 43 % fewer parameters. M1 overfits after epoch 3.
- **Image size was the most influential hyperparameter** (+1.4 points at 128×128, at roughly 3× the training time). Optimizer, batch size and L2 changed results by amounts comparable to run-to-run noise: retraining with the same seed moved validation accuracy by 0.5–0.6 points because of GPU non-determinism.
- **Extreme class weights broke M3.** `balanced` weights ranged from 0.22 to 211.6 and the model failed to train. This is a hypothesis, not a verified cause: M3 changed augmentation and class weights at the same time. Capped weights or oversampling would be the next thing to try.
- **Transfer learning was under-trained, not necessarily worse.** Both models were still improving at the epoch limit (10 frozen + 15 fine-tuning epochs, lr 1e-5), so this comparison only holds for that training budget.

### Error analysis

On the test set, the models fail on the same hard cases: characters in unusual outfits (Nelson with a top hat), seen from behind, small within a crowded scene, drawn on a book cover, or visually similar (Grampa Simpson vs. Homer).

![M4c test errors](assets/m4c_test_errors.png)

On validation (111 errors for M4c), additional patterns appear: several characters in the same frame where the label is not the most visible one, extreme close-ups, near-identical characters (Selma and Patty), a bias toward the majority class (Homer), and **overconfident wrong predictions** (confidence 0.99–1.00), so the probabilities are poorly calibrated.

Per-class F1 on the 20 test classes is at least 0.979 for both final models.

![M4c confusion matrix](assets/m4c_confusion_matrix.png)

## Limitations

- **The test set covers only 20 of the 42 classes** (47–50 images each), and its images are easier than training ones (smaller and cleaner; test accuracy is consistently 3–5 points above validation). The 99 % figure does not extend to minor characters: for classes with fewer than 50 training images, validation recall ranged from 0 to 0.875, based on only 1–9 validation images each.
- **Possible near-duplicates between test and validation.** There are no byte-identical files (MD5 check), but at least one test frame (Nelson with a top hat) looks practically the same as a validation frame. No systematic near-duplicate search was done, so test accuracy may be slightly overestimated.
- **Single run per configuration.** Differences under ~0.6 points are not significant.
- **Several runs hit the epoch limit** (M3, M4b, M5a, M5b and both final models), so more training might have helped.

### Possible improvements
- Repeat M3 separating augmentation and class weights, with capped weights or oversampling.
- More epochs for transfer learning and for the final models; augmentation + L2 on top of M4c.
- Perceptual hashing to look for near-duplicates across splits.
- Several seeds per top model; cross-validation for minority classes.

## How to run

The notebook is designed for a **GPU** environment (Kaggle Notebooks or Colab). On Kaggle, enable *Internet* in the notebook settings to download the ImageNet weights used in the transfer learning experiments.

```bash
git clone https://github.com/matowastaken/simpsons-character-cnn-classifier.git
cd simpsons-character-cnn-classifier

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook simpsons_cnn_classifier.ipynb
```

The dataset is downloaded with `kagglehub`; if it asks for authentication, run `kagglehub.login()` or set `KAGGLE_USERNAME` and `KAGGLE_KEY`. Running the notebook creates `figuras/` (plots), `resultados/` (CSV tables and classification reports) and `modelos/` (weights; ignored by git).

**Environment used for the reported results:** Kaggle Notebooks with 2× Tesla T4 (TensorFlow uses only the first one), Python 3.13.15, TensorFlow 2.20.0, Keras 3.13.2, NumPy 2.1.3, scikit-learn 1.6.1, OpenCV 4.14.0, kagglehub 1.0.2.

## Repository structure

```
├── simpsons_cnn_classifier.ipynb   # full analysis, experiments and outputs (Spanish)
├── requirements.txt
├── assets/                         # figures used in this README (extracted from the notebook)
└── .gitignore
```

## Credits

Dataset by [Alexandre Attia](https://github.com/alexattia/SimpsonRecognition). *The Simpsons* and its characters belong to their respective owners; this is an educational project and is not affiliated with or endorsed by them.

## Stack

Python · TensorFlow / Keras · scikit-learn · OpenCV · pandas · matplotlib
