# Bone Fracture Detection with TensorFlow

A TensorFlow/Keras pipeline for detecting fractures in X-ray images:
augmentation, class-distribution analysis, staged training and training-history
plots.

## Read this before citing any result

**This repository reports no evaluation metrics, and this section exists so
that absence is not mistaken for an oversight.**

Training was run — `enhanced_training_history.png`,
`training_history_improved.png`, `class_distribution.png` and
`data_validation.png` are all outputs of real runs, and `train_model.py`
computes AUC during training. But no accuracy, AUC, sensitivity, dataset size
or class balance has ever been written down, and the dataset is not included,
so the numbers cannot be reproduced from what is here.

For a *medical* classifier that gap matters more than for anything else,
because the questions a reviewer will ask first are exactly the ones this
repository cannot answer.

### What an evaluation here has to report

Accuracy is the wrong headline metric for this problem.

- **Sensitivity at a fixed specificity.** Missing a fracture and over-calling
  one carry very different costs, so a single accuracy figure hides the
  trade-off that actually matters clinically.
- **A test split held out by patient, not by image.** Several X-rays often come
  from the same patient. Splitting by image puts the same patient on both sides
  and inflates the score by rewarding the model for recognising patients rather
  than fractures. This is the most common way medical imaging results end up
  misleading, and nothing in this repository documents which kind of split was
  used.
- **Per-class recall and a confusion matrix**, not just an aggregate.
- **Dataset size, source and class balance.**

Until those are run and recorded, treat this as a training pipeline, not as a
working classifier.

## What is here

| File | Purpose |
|---|---|
| `train_model.py` | Staged training with augmentation, class-balance analysis and history plots |
| `dataset.py` | Dataset loading and preprocessing |
| `app.py` | Inference application |
| `test.py` | TensorFlow / GPU environment diagnostic — **not a test suite** |
| `test2.py` | A second diagnostic script |
| `*.png` | Training history and data distribution plots from real runs |

**The dataset is not committed.** `train_model.py` expects
`train_dataset.csv` and `test_dataset.csv` in the working directory, pointing
at image paths. Neither the CSVs nor the images are in this repository, so
training cannot be reproduced from a fresh clone without supplying them.

## Setup

Python 3.11; TensorFlow's Windows GPU support does not extend past it.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python test.py          # confirms whether TensorFlow sees a GPU
python train_model.py   # needs train_dataset.csv and test_dataset.csv
```

GPU training needs CUDA 11.8 and cuDNN 8.6. It runs on CPU, slowly.

## Known rough edges

- **No metrics**, as above.
- **`test.py` and `test2.py` are diagnostics, not tests**, and their names mean
  pytest will try to collect and import them.
- **No dataset provenance** — the source and licence of the X-ray images are not
  recorded, which for medical data is a problem in its own right.

## Licence

MIT, per [LICENSE](LICENSE). This is research and educational code; it is not a
medical device and must not be used to make clinical decisions.
