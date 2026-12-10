# Group 5: Music Genre Classification (GTZAN)

This project classifies music clips into 10 genres using the GTZAN dataset. It compares five approaches, each in its own notebook or section, using one shared evaluation protocol so that the results can be compared directly.

**Best result:** a dense neural network (DNN) trained on spectral summaries computed from the raw audio. It reached **83.9% cross-validated song accuracy** and **79.9% test song accuracy**. The baseline SVM scored 77.4% and 77.0%. See [RESULTS.md](RESULTS.md) for the full comparison.

## Dataset

[GTZAN Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) (Kaggle: `andradaolteanu/gtzan-dataset-music-genre-classification`)

- 1,000 tracks, each 30 seconds long, 100 per genre. The genres are blues, classical, country, disco, hiphop, jazz, metal, pop, reggae and rock.
- `features_3_sec.csv`: each track is cut into ten 3-second segments, which gives 9,990 rows with 57 audio features each (chroma, RMS, spectral centroid, bandwidth, rolloff, zero-crossing rate, harmony/percussive, tempo, and MFCC 1–20 mean and variance).
- `features_30_sec.csv`: the same 57 features computed once per full track (1,000 rows). Only the transfer learning model uses it.
- `genres_original/`: the raw `.wav` audio. Only the DNN uses it.

## The five models

| # | Model | Notebook | Input |
|---|-------|----------|-------|
| 1 | **Baseline**: Logistic Regression, Random Forest, SVM (RBF) | [baseline_model.ipynb](baseline_model.ipynb) | 3-second CSV features |
| 2 | **Gradient Boosting**: `HistGradientBoostingClassifier`, default and tuned | [gradient_boosting_model.ipynb](gradient_boosting_model.ipynb) | 3-second CSV features |
| 3 | **Transfer learning (frozen)**: MLP pretrained on 3-second segments, frozen, with a logistic regression head on 30-second features | [transfer_learning_model.ipynb](transfer_learning_model.ipynb) | 3-second CSV (pretraining) and 30-second CSV |
| 4 | **Transfer learning (fine-tuned)**: the same pretrained MLP, fine-tuned on 30-second features | [transfer_learning_model.ipynb](transfer_learning_model.ipynb) | 3-second CSV (pretraining) and 30-second CSV |
| 5 | **Deep neural network**: Keras dense network on spectrogram-derived features, with 5 input variants | [AItoolsDNN.ipynb](AItoolsDNN.ipynb) | Raw audio, processed with librosa |

## Evaluation protocol (shared by all notebooks)

The baseline notebook defines the protocol (section 3b). Every other notebook copies it unchanged.

- **Track-level split:** `GroupShuffleSplit` (80/20, `random_state=42`) on track IDs, which gives **800 training tracks (7,993 segments)** and **200 test tracks (1,997 segments)**. All ten segments of a track stay on the same side of the split, so no song can leak from training into testing.
- **Cross-validation:** 5-fold `StratifiedGroupKFold` over the training tracks only, again grouped by track.
- **Song-level prediction:** models predict each 3-second segment. A track's genre is the **majority vote** of its ten segments.
- **Headline metric:** `cv_track_accuracy`. Models are chosen and tuned using CV scores only, and the test set is scored **once** per final model.
- **Noise rule:** a gain smaller than the baseline's fold-to-fold standard deviation (about ±0.039) counts as within normal noise. On a 200-track test set, one track equals 0.5 percentage points.
- Any scaling or feature engineering happens inside a scikit-learn `Pipeline` (or inside `fit()`), so it is learned from the training folds only.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux
.venv/bin/python -m pip install -r requirements.txt
```

The baseline, gradient boosting and transfer learning notebooks download the dataset automatically through `kagglehub`. To use a local copy instead, set `DATA_DIR` in the "Load data" cell.

### Extra requirements for the DNN notebook

`AItoolsDNN.ipynb` also needs packages that are **not** listed in `requirements.txt`:

```bash
pip install tensorflow librosa joblib
```

The notebook was run with TensorFlow 2.17 on CPU. It reads `features_3_sec.csv` and the `genres_original/` audio folder from the notebook's own folder or from a `Data/` subfolder, and it extracts `genres_original.zip` if needed. It does **not** use `kagglehub`. Computed features and per-fold results are cached in `dnn_results/`, so an interrupted run resumes where it stopped.

## Repository layout

```
.
├── baseline_model.ipynb            # Model 1: LogReg / RF / SVM baselines and the shared protocol
├── gradient_boosting_model.ipynb   # Model 2: HistGradientBoosting (default and tuned)
├── transfer_learning_model.ipynb   # Models 3 and 4: 3s to 30s transfer learning (frozen and fine-tuned)
├── AItoolsDNN.ipynb                # Model 5: Keras DNN on audio-derived spectral features
├── requirements.txt
├── README.md
└── RESULTS.md                      # Full results and comparison
```

## Contributors

| Model | Author |
|-------|--------|
| Baseline and shared evaluation protocol | Vivyana Swedowski |
| Gradient Boosting | Vivyana Swedowski |
| Transfer learning | Max Barty |
| Deep neural network | Felix Kimeu |
