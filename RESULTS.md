# Results: Music Genre Classification (GTZAN)

Every number on this page comes from the saved outputs of the project notebooks. All models use the same train/test tracks and the same five cross-validation folds (see the [README](README.md#evaluation-protocol-shared-by-all-notebooks)).

**How to read the tables**

- **CV track acc** is the main metric: the mean song-level accuracy across the five folds, on training tracks only, with its standard deviation. Models were chosen and tuned using this score.
- **Test track acc** and **Test track F1** come from the 200 held-out test tracks, each scored once. F1 is macro-averaged over the 10 genres.
- **Segment acc** is accuracy on individual 3-second clips before the majority vote.

## Overall leaderboard

The best configuration from each model, ranked by CV track accuracy:

| Rank | Model | CV track acc | Test track acc | Test track F1 | Test segment acc |
|---:|---|---|---|---|---|
| 1 | **DNN: spectral summaries + batch norm** | **0.839 ± 0.026** | **0.799**¹ | 0.792 | 0.737 |
| 2 | Gradient Boosting (tuned) | 0.804 ± 0.039 | 0.795 | 0.792 | 0.718 |
| 3 | Baseline: SVM (RBF) | 0.774 ± 0.039 | 0.770 | 0.759 | 0.691 |
| 4 | Transfer learning: fine-tuned 3s MLP on 30s features | 0.758 ± 0.041 | 0.755 | 0.753 | n/a² |
| 5 | Transfer learning: frozen 3s embedding + LogReg | 0.754 ± 0.041 | 0.755 | 0.750 | n/a² |

¹ The DNN was tested on 199 tracks, not 200: one test track (`jazz.00054`) has a corrupt audio file that librosa cannot decode.
² The 30-second models make one prediction per track, so they have no segment-level score.

### Did each model beat the baseline?

Under the team rule, a gain must exceed the baseline's fold-to-fold standard deviation (about 0.039) to count as more than noise.

| Model | CV gain vs SVM baseline | Verdict |
|---|---|---|
| DNN (spectral + BN) | **+6.4 pp** | **Beyond noise**. It also beat the baseline in all 5 folds, by 3.1 to 10.0 pp. |
| Gradient Boosting (tuned) | +3.0 pp | Within noise, although it also leads on the test set (+2.5 pp) |
| Gradient Boosting (default) | +0.4 pp | Within noise |
| Transfer: fine-tuned | −1.6 pp | Below baseline |
| Transfer: frozen | −2.0 pp | Below baseline |

---

## Model 1: Baselines (`baseline_model.ipynb`)

Three scikit-learn models with default or near-default settings and no tuning, each trained on the 57 features from the 3-second CSV with `StandardScaler`.

| Model | CV track acc | CV segment acc | Test segment acc | Test track acc | Test track F1 |
|---|---|---|---|---|---|
| **SVM (RBF)** | **0.774 ± 0.039** | 0.701 | 0.691 | **0.770** | 0.759 |
| Random Forest (300 trees) | 0.745 ± 0.044 | 0.688 | 0.690 | 0.755 | 0.751 |
| Logistic Regression | 0.742 ± 0.011 | 0.658 | 0.650 | 0.735 | 0.731 |

- The **SVM (RBF)** was chosen as the reference model for the rest of the project.
- Taking the majority vote over a track's segments adds about 8 points of accuracy over single segments for the SVM (0.691 to 0.770 on test).
- Source: these outputs are saved in the earlier version of the notebook (commit `eb59b3a`). The current `baseline_model.ipynb` is saved without outputs. `gradient_boosting_model.ipynb` re-runs the same SVM and gets identical numbers.

## Model 2: Gradient Boosting (`gradient_boosting_model.ipynb`)

The model is `HistGradientBoostingClassifier`, scikit-learn's equivalent of LightGBM. It needs no scaling. Tuning used `RandomizedSearchCV` with 20 candidates over the team's `CV_SPLITS`, scored with a custom track-level (majority vote) scorer.

| Model | CV track acc | CV segment acc | Test segment acc | Test track acc | Test track F1 |
|---|---|---|---|---|---|
| SVM (RBF) baseline (re-run) | 0.774 ± 0.039 | 0.701 | 0.691 | 0.770 | 0.759 |
| Gradient Boosting (default) | 0.778 ± 0.042 | 0.722 | 0.715 | 0.760 | 0.755 |
| **Gradient Boosting (tuned)** | **0.804 ± 0.039** | 0.737 | 0.718 | **0.795** | **0.792** |

**Best hyperparameters:** `learning_rate=0.141`, `max_iter=393`, `max_leaf_nodes=9`, `min_samples_leaf=73`, `l2_regularization=0.0017`

The five best settings scored between 0.793 and 0.804 in CV. This narrow range means the model is not very sensitive to tuning, as long as the trees stay small and strongly regularized.

## Models 3 and 4: Transfer learning, 3 s to 30 s (`transfer_learning_model.ipynb`)

**Idea:** pretrain an MLP with hidden layers of 256 and 128 units on the many 3-second segments (about 6,400 to 8,000 rows), then reuse it for a model that sees **one 30-second feature row per track** (only 800 rows). Pretraining happens inside `fit()` on the training fold's tracks only, so validation and test tracks never leak into it.

| Model | CV track acc | Test track acc | Test track F1 |
|---|---|---|---|
| **Transfer: fine-tuned 3s MLP** (lr = 1e-4) | **0.758 ± 0.041** | 0.755 | 0.753 |
| Transfer: frozen 3s embedding + LogReg | 0.754 ± 0.041 | 0.755 | 0.750 |
| 30s only: MLP from scratch (same architecture) | 0.720 ± 0.041 | 0.760 | 0.763 |
| 30s only: Logistic Regression | 0.712 ± 0.023 | 0.695 | 0.710 |
| 30s only: SVM (RBF) | 0.711 ± 0.043 | 0.700 | 0.701 |

**Fine-tuning learning rate sweep (CV only):**

| finetune_lr | CV track acc |
|---|---|
| 1e-2 | 0.732 ± 0.020 |
| 1e-3 | 0.753 ± 0.045 |
| **1e-4** | **0.758 ± 0.041** |
| 1e-5 | 0.753 ± 0.043 |

**Conclusions**

- Transfer improved on the best 30-second model trained without transfer by **+3.8 pp in CV**. That gain is within the fold-to-fold noise (±0.041).
- On the test set, the MLP trained from scratch was slightly ahead (0.760 vs 0.755), a difference of one track.
- No 30-second model beat the **3-second SVM with majority voting** (0.774 CV). Voting over ten short segments works better than one summary row per track.
- Source: these outputs are saved in the earlier version of the notebook (commit `eb59b3a`). The model code is identical in the current notebook, which is saved without outputs.

## Model 5: Deep neural network (`AItoolsDNN.ipynb`)

The DNN computes its **own features from the raw audio** with librosa, for each 3-second segment. It then trains a Keras dense network: hidden layers of 128, 64 and 32 units, ReLU, dropout 0.1, the Adam optimizer with learning rate 1e-3, batch size 64 and 60 epochs. Five input variants were compared:

| Input variant | Features | CV track acc | CV segment acc | CV track F1 |
|---|---|---|---|---|
| SVM baseline (re-run on CSV) | 57 | 0.775 ± 0.047 | 0.709 | 0.770 |
| Flat reference: 64×64 mel spectrogram, flattened | 4,096 | 0.634 ± 0.039 | 0.547 | 0.620 |
| Mel summaries: mean, std, p10 and p90 per mel band | 256 | 0.738 ± 0.042 | 0.666 | 0.730 |
| Spectral summaries: mel, MFCC and deltas, chroma, contrast, spectral shape, rhythm | 544 | 0.819 ± 0.018 | 0.745 | 0.810 |
| **Spectral summaries + batch norm** | 544 | **0.839 ± 0.026** | **0.759** | **0.834** |
| Spectral + batch norm + early-stopping epoch selection | 544 | 0.839 ± 0.042 | 0.759 | 0.832 |

**Test set results for the selected model (Spectral + BN, 81,322 parameters):**

| Model | Test segment acc | Test segment F1 | Test track acc | Test track F1 |
|---|---|---|---|---|
| SVM baseline | 0.692 | 0.684 | 0.769 | 0.759 |
| Flat reference DNN | 0.548 | 0.542 | 0.628 | 0.624 |
| **Spectral + BN DNN** | **0.737** | **0.732** | **0.799** | **0.792** |

**Per-fold CV gain over the baseline** (percentage points): +5.6, +7.5, +3.1, +10.0, +5.6. The DNN won in every fold.

**Conclusions**

- How the input is represented mattered more than the network itself. Feeding the raw flattened spectrogram to a dense network did much worse than the baseline (0.634). Hand-crafted spectral summaries pushed the same architecture to 0.819.
- Batch normalization added about 2 points (0.819 to 0.839) and reduced the variance across folds.
- Early-stopping epoch selection gave no further gain, so the simpler model trained for a fixed 60 epochs was kept.
- The re-run baseline here differs from the main protocol by about 0.001 (0.775 vs 0.774 CV, 0.769 vs 0.770 test) because one test track had to be dropped.

---

## Per-genre performance (test set, track level, F1)

Per-class reports were saved for three of the models. The DNN notebook reports only overall metrics.

| Genre | SVM baseline | Gradient Boosting (tuned) | Transfer (fine-tuned) |
|---|---|---|---|
| blues | 0.77 | **0.82** | 0.75 |
| classical | 0.87 | **1.00** | 0.96 |
| country | 0.83 | **0.89** | 0.82 |
| disco | 0.68 | 0.64 | **0.70** |
| hiphop | 0.61 | **0.71** | 0.69 |
| jazz | 0.95 | **0.98** | 0.93 |
| metal | 0.88 | **0.90** | 0.83 |
| pop | **0.74** | **0.74** | 0.69 |
| reggae | 0.57 | **0.58** | 0.56 |
| rock | **0.68** | 0.67 | 0.60 |
| **macro avg** | 0.76 | **0.79** | 0.75 |

- **Easiest genres:** classical, jazz and metal score F1 ≥ 0.83 for every model.
- **Hardest genres:** **reggae** (F1 ≈ 0.57) and **rock** (F1 ≈ 0.60–0.68), followed by disco. Reggae recall is especially low, between 0.43 and 0.48 for all three models: more than half of the reggae tracks are predicted as other genres.

## Key takeaways

1. **Best model: the DNN on audio-derived spectral summaries + batch norm.** It reached 0.839 CV and 0.799 test, and it is the only model whose gain over the baseline (+6.4 pp) clearly exceeds the fold-to-fold noise.
2. **Tuned gradient boosting is a close second on the test set** (0.795) and needs only the provided CSV features, without TensorFlow or audio processing. Its CV gain (+3.0 pp) is within noise.
3. **Majority voting over 3-second segments works.** It adds 6 to 9 points over segment-level test accuracy for every model and beats every model that uses only the 30-second features.
4. **Transfer learning helped the 30-second models** (+3.8 pp CV over training from scratch), but not enough to catch the 3-second baseline.
5. **Feature representation matters more than model complexity.** The same DNN went from 0.634 to 0.839 when its input changed from a raw spectrogram to spectral summaries.
6. **Small test set:** with only 200 test tracks, a difference of 1 to 3 tracks (0.5 to 1.5 pp) between models should be treated as noise.
