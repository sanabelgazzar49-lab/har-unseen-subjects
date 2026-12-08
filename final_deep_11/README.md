# Smartphone activity recognition on unseen subjects (UCI HAR): RF vs SVM vs 1D CNN

## Research question
How well can a model recognize everyday activities when evaluated on people
who were not represented in its training data? Activity-recognition models may
learn patterns specific to the people in the training set and perform less
reliably for new users.

## Data
UCI HAR (Anguita et al., ESANN 2013): 30 subjects, 6 activities, 10,299 windows
(128 readings, 50% overlap, 9 channels), 561 engineered features. License CC BY 4.0.
The raw data is not stored in this repository; the notebook downloads it automatically from the UCI repository.
Official split: 21 training subjects / 9 test subjects [2, 4, 9, 10, 12, 13, 18, 20, 24].
Within the 21 training subjects, [1, 6, 22, 25] form the validation set of the first
CNN protocol; the other 17 subjects are used to fit the models.

## Models and inputs
- Random Forest (baseline): 561 features. Parameters: {'max_depth': 20, 'min_samples_leaf': 5, 'max_features': 'sqrt', 'n_estimators': 300}
- SVM (RBF) with StandardScaler: 561 features. Parameters: {'C': 100, 'gamma': 0.0001}
- 1D CNN (25,158 parameters): raw signals (128 x 9), standardized with training
  statistics only. Adam 1e-3, batch 64, 2 epochs (chosen by GroupKFold).
- Task: single-label multi-class classification (6 classes). Primary metric: macro-F1.
  A majority-class predictor reaches about 0.19 accuracy.

## Protocol (in the order of the notebook)
- Step 1: subject-wise split; standardization from training subjects only.
- Step 2: RF tuning with GroupKFold (5 folds) on the 21 training subjects.
- Step 3: SVM tuning with the same folds (grid over C and gamma, then a local
  extension; rule: change only if the CV gain exceeds 0.005; the gain was +0.001).
- Step 4: CNN epochs chosen with GroupKFold (5 folds x 2 seeds x 40 epochs) on the
  21 training subjects; rule: smallest epoch within 0.002 of the best mean macro-F1.
- Step 5: official split, 30 seeds for RF and CNN (SVM is deterministic).
  These measure training randomness only; the test subjects never change.
- Step 6: K-Fold on all 30 subjects: GroupKFold (unseen subjects) vs StratifiedKFold
  (random windows), 5 folds each; CNN with 3 seeds. macro-F1 per subject
  (30 paired observations); bootstrap CIs over subjects (B=5000, seed 2026).
- Step 7: Shapiro-Wilk on paired differences; Wilcoxon and sign-flip permutation
  (200,000 flips), two-sided; Holm within each family (H1 and H2: 6 tests;
  H3 exploratory: 3 tests). Paired t-test only as a side check.
- Step 8: runtime comparison (training, inference, model size, tuning cost).

## Results
### Official split (9 test subjects)
| model | n_runs | macro_f1 | accuracy |
|---|---|---|---|
| RF | 30 | 0.9268 ± 0.0018 | 0.9299 ± 0.0018 |
| CNN | 30 | 0.9183 ± 0.0049 | 0.9175 ± 0.0046 |
| SVM | 1 | 0.9535 (deterministic) | 0.9539 |

Mann-Whitney RF vs CNN (30 seeds): U=871, p=5.07e-10,
mean difference +0.0085 (training randomness only).

### K-Fold on 30 subjects (mean per-subject macro-F1, 95% bootstrap CI)
| quantity | mean | ci95_low | ci95_high |
|---|---|---|---|
| RF (unseen) | 0.9289 | 0.9056 | 0.9498 |
| SVM (unseen) | 0.9509 | 0.9319 | 0.9666 |
| CNN (unseen) | 0.9300 | 0.8987 | 0.9574 |
| RF (random) | 0.9719 | 0.9626 | 0.9803 |
| SVM (random) | 0.9821 | 0.9757 | 0.9879 |
| CNN (random) | 0.9494 | 0.9275 | 0.9689 |
| inflation RF (random - unseen) | 0.0430 | 0.0279 | 0.0616 |
| inflation SVM (random - unseen) | 0.0312 | 0.0174 | 0.0492 |
| inflation CNN (random - unseen) | 0.0194 | 0.0042 | 0.0400 |
| CNN - RF (unseen) | 0.0011 | -0.0231 | 0.0262 |
| CNN - SVM (unseen) | -0.0209 | -0.0458 | 0.0015 |
| SVM - RF (unseen) | 0.0220 | 0.0078 | 0.0380 |

### Hypothesis tests (Holm-adjusted p-values)
H1: differences on unseen subjects. H2: inflation (random minus unseen) differs
from 0. H3 (exploratory): inflation differs between models.

| hypothesis | quantity | mean | median | holm_wilcoxon | holm_permutation | significant (both Holm < 0.05) |
|---|---|---|---|---|---|---|
| H1 | unseen: CNN - RF | 0.0011 | -0.0004 | 0.974 | 0.93 | False |
| H1 | unseen: SVM - RF | 0.0220 | 0.0206 | 0.0217 | 0.0257 | True |
| H1 | unseen: CNN - SVM | -0.0209 | 0.0041 | 0.56 | 0.183 | False |
| H2 | inflation RF | 0.0430 | 0.0270 | 2.63e-05 | 3e-05 | True |
| H2 | inflation SVM | 0.0312 | 0.0184 | 2.34e-05 | 3e-05 | True |
| H2 | inflation CNN | 0.0194 | 0.0038 | 0.0217 | 0.0261 | True |
| H3 (exploratory) | inflation: CNN - RF | -0.0236 | -0.0193 | 0.0175 | 0.0306 | True |
| H3 (exploratory) | inflation: SVM - RF | -0.0118 | -0.0038 | 0.0919 | 0.17 | False |
| H3 (exploratory) | inflation: CNN - SVM | -0.0118 | -0.0073 | 0.062 | 0.17 | False |

### Runtime (CPU: x86_64 x2 cores | GPU: Tesla T4)
| model | hardware | train_sec_mean | train_sec_std | n_train_runs | infer_ms_per_window | infer_ms_std | size |
|---|---|---|---|---|---|---|---|
| RF | CPU | 29.563 | 1.937 | 30 | 0.076 | 0.009 | 300 trees, 88,590 nodes |
| SVM (RBF) | CPU | 1.285 | 0.327 | 5 | 0.807 | 0.399 | 999 support vectors |
| CNN (GPU) | GPU | 9.720 | 2.016 | 30 | 0.217 | 0.400 | 25,158 parameters |
| CNN (CPU only) | CPU | 22.842 | 4.281 | 5 | 0.138 | 0.099 | 25,158 parameters |

Inference time is per window with batch prediction (not single-sample latency).
CNN training time includes one-time graph building and covers only 2 epochs.

## What the results support
- Random-window evaluation overestimates performance for all three models; the effect
  is concentrated in a minority of subjects (median inflation is below the mean).
- SVM is better than RF on unseen subjects; no CNN vs RF difference could be shown.
- The smaller CNN inflation is partly due to short training (lower random-window score),
  so it is not evidence of better generalization.

## Limitations
- One dataset and 30 subjects; confidence intervals are wide.
- Hyperparameters and the CNN epoch count were selected with CV on the 21 training
  subjects, which are part of the 30 used in K-Fold, so K-Fold is slightly optimistic.
- The CNN uses 3 seeds in K-Fold. The 30 seeds on the official
  split do not capture variation between subjects.
- SVM was added as a second classical model; Holm covers the six confirmatory tests.
- Sensitivity analysis (results/stability_30_seeds_earlystop_val4.csv): an earlier CNN
  protocol (early stopping on the 4-subject validation set) stopped at epoch 1 in most
  runs; CNN macro-F1 0.9127 +/- 0.0121 on the official split.
- Runtimes were measured on a Colab server, not on a phone.

## Files
- results/: CSV files for every table above, and environment.txt
- figures/: all figures (main result: 08_main_result.png)
- checkpoint/: saved models and predictions (large files may be excluded)

## Reproduce
Run the notebook top to bottom on Google Colab (GPU recommended).
Approximate time on a T4: RF tuning 31 min, K-Fold 15 min, 30 seeds about 25 min,
CNN epoch selection 6 min.
All seeds are fixed (2026; CNN seeds 0 to 29).