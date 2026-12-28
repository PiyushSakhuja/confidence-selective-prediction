# Confidence-Aware Selective Prediction Under Controlled Distribution Shift

> **Research project:** Evaluating whether confidence-based abstention remains reliable when the input distribution changes.

**Paper / preprint:** [Add paper link here](https://drive.google.com/file/d/15eqZ4Lb6EUCTW3uSkcw_JqBhvAfRYSZB/view?usp=sharing)  
**Authors:** [Add author names]  
**Dataset:** CIFAR-10  
**Framework:** PyTorch

---

## Overview

Modern classifiers can make incorrect predictions while assigning them high confidence. Selective prediction addresses this by allowing a model to abstain from answering when its confidence is below a threshold.

This project studies how confidence-based selective prediction behaves under controlled distribution shifts. A SmallCNN classifier is trained on CIFAR-10, then evaluated on clean test data and on test data modified with four synthetic corruptions:

- Gaussian noise
- Gaussian blur
- Increased brightness
- Image rotation

Two threshold-selection policies are compared:

1. **Fixed-threshold selection:** a single confidence threshold is selected using clean calibration data to target approximately 90% coverage.
2. **Coverage-controlled selection:** separate thresholds are selected on clean calibration data for target coverages of 70%, 80%, 90%, and 95%.

The thresholds are calibrated only on the clean calibration split and then applied unchanged to every test condition. This is intentional: the resulting change in achieved coverage under distribution shift is measured rather than corrected by recalibrating on shifted test data.

The project also evaluates **temperature scaling** as a post-hoc confidence-calibration method.

## Research question

**When confidence thresholds are calibrated on clean data, how reliably do fixed-threshold and coverage-controlled selective prediction policies behave under distribution shift?**

More specifically, the experiments examine:

- How classification accuracy changes as corruption severity increases.
- Whether confidence remains a useful indicator of correctness under shift.
- How selective risk and selective accuracy change at different coverage levels.
- Whether clean-calibration thresholds preserve their target coverage on shifted data.
- Whether temperature scaling improves confidence calibration across the evaluated conditions.

## Method

### 1. Dataset split

The project uses CIFAR-10 with a reproducible split (seed `42`):

| Split | Samples | Purpose |
|---|---:|---|
| Training | 45,000 | Model training |
| Calibration | 5,000 | Temperature fitting and threshold selection |
| Test | 10,000 | Final evaluation |

The training and calibration subsets are drawn from the original CIFAR-10 training set. The official CIFAR-10 test set is kept separate for final evaluation.

Training uses data augmentation (random crop and horizontal flip). Calibration and test data use the standard CIFAR-10 normalization without training augmentation.

### 2. Model

A custom **SmallCNN** is implemented in PyTorch. Its feature extractor consists of three convolutional blocks:

- `Conv2D → BatchNorm → ReLU → MaxPool`
- Channel widths: `32 → 64 → 128`

The classifier head contains a fully connected layer, ReLU, dropout (`0.3`), and a final 10-class output layer.

Training configuration in the implementation:

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | `1e-3` |
| Batch size | `128` |
| Epochs | `20` by default |
| Loss | Cross-entropy |
| Random seed | `42` |
| Checkpoint selection | Highest calibration accuracy |

### 3. Controlled distribution shifts

Shifts are applied to raw test images in the `[0, 1]` range before normalization. Severity `0` represents the unmodified clean test set.

| Severity | Gaussian noise σ | Gaussian blur σ | Brightness factor | Rotation |
|---:|---:|---:|---:|---:|
| 0 | — | — | — | — |
| 1 | 0.02 | 0.4 | 1.2 | 5° |
| 2 | 0.04 | 0.7 | 1.4 | 12° |
| 3 | 0.06 | 1.0 | 1.6 | 20° |
| 4 | 0.09 | 1.5 | 1.8 | 35° |

This produces 17 evaluation conditions: one clean condition plus four severity levels for each of the four shift types. Each condition contains the same 10,000 CIFAR-10 test examples.

### 4. Selective prediction policies

For a prediction with confidence score \(c(x)\) and threshold \(\tau\), the model accepts the prediction when:

\[
c(x) \geq \tau
\]

Otherwise, it abstains.

**Fixed threshold:** the threshold is selected from clean calibration confidences to target 90% coverage.

**Coverage-controlled thresholds:** thresholds are separately selected from the same clean calibration set for target coverage levels:

\[
\{0.70,\ 0.80,\ 0.90,\ 0.95\}
\]

All selected thresholds are then held fixed during test evaluation. They are not recomputed using shifted test data. Consequently, achieved coverage can move away from its calibration target as the distribution changes.

### 5. Temperature scaling

A single scalar temperature \(T\) is fitted using calibration logits by minimizing negative log-likelihood over a grid of candidate temperatures. Calibrated probabilities are computed as:

\[
p_T(y \mid x) =
\operatorname{softmax}\left(\frac{z(x)}{T}\right)
\]

where \(z(x)\) denotes the model logits.

The same fitted temperature is applied to the clean and shifted test conditions. It is not refitted separately for each shift.

## Evaluation metrics

The implementation reports:

| Metric | What it measures |
|---|---|
| Accuracy | Fraction of all predictions that are correct, before abstention |
| Coverage | Fraction of examples accepted by the selection policy |
| Selective accuracy | Accuracy among accepted predictions |
| Selective risk | Error rate among accepted predictions |
| Risk-coverage curve | Selective risk as coverage varies across confidence thresholds |
| AURC | Area under the risk-coverage curve; lower is generally better |
| ECE | Expected Calibration Error; lower indicates better confidence calibration |

## Results snapshot

The following values are taken from the saved experiment outputs in `results/metrics/`.

### Clean test condition

| Metric | Raw confidence | Temperature-scaled confidence |
|---|---:|---:|
| Accuracy | 0.7997 | 0.7997 |
| ECE | 0.0204 | 0.0101 |
| AURC | 0.0545 | 0.0546 |

The saved temperature is **T = 1.08**.

On the clean test condition, temperature scaling reduced ECE from approximately `0.0204` to `0.0101` (about a 50% relative reduction). Classification accuracy remained unchanged, as expected for scalar temperature scaling, which changes confidence values but not the predicted class ordering.

### Accuracy under distribution shift

The table below reports raw classification accuracy before abstention, from `table1_summary.csv`.

| Condition | Severity 1 | Severity 2 | Severity 3 | Severity 4 |
|---|---:|---:|---:|---:|
| Gaussian noise | 0.7786 | 0.6362 | 0.4550 | 0.2913 |
| Gaussian blur | 0.7942 | 0.6392 | 0.4797 | 0.3341 |
| Brightness | 0.7876 | 0.7646 | 0.7334 | 0.6911 |
| Rotation | 0.7440 | 0.7059 | 0.5739 | 0.3006 |

The results show that the evaluated corruptions affect the classifier differently. In this experiment, stronger noise, blur and rotation produce substantial accuracy degradation, while the tested brightness changes have a more gradual effect.

### Figures

The repository includes generated plots for further inspection:

| Figure | Description |
|---|---|
| `shift_examples.png` | Visual examples of each corruption and severity |
| `training_curves.png` | Training and calibration loss/accuracy |
| `reliability_diagram_before_after.png` | Clean-test reliability before and after temperature scaling |
| `fig2_accuracy_vs_severity.png` | Accuracy as corruption severity increases |
| `fig3_risk_coverage_curves_raw.png` | Risk-coverage curves using raw confidence |
| `fig3_risk_coverage_curves_calibrated.png` | Risk-coverage curves using calibrated confidence |
| `fig4_aurc_vs_severity.png` | AURC across corruption severity |
| `fig5_coverage_drift_raw.png` | Coverage drift under shift for raw confidence |
| `fig6_ece_vs_severity.png` | ECE across corruption severity |

## Repository structure

```text
confidence-selective-prediction/
├── src/
│   ├── __init__.py
│   ├── data.py              # CIFAR-10 splits and data loaders
│   ├── model.py             # SmallCNN architecture
│   ├── train.py             # Model training and training curves
│   ├── shifts.py            # Corruption generation and examples
│   ├── inference.py         # Logits and prediction export
│   ├── temp_scaling.py      # Temperature fitting and calibration
│   ├── selection.py         # Threshold-selection policies
│   ├── metrics.py           # Selective prediction metrics
│   ├── plots.py             # Result visualizations
│   ├── run_analysis.py      # End-to-end metrics analysis
│   ├── utils.py             # Reproducibility and device utilities
│   └── make_dummy_data.py   # Dummy data helper
├── models/                  # Local model checkpoints (not tracked)
├── data/                    # Local dataset and shifted tensors (not tracked)
├── results/
│   ├── figures/             # Generated plots
│   └── metrics/             # CSV metrics, thresholds and logits
├── requirements.txt
└── README.md
```

Large generated artifacts such as model checkpoints, shifted image tensors and logits are excluded from version control. They need to be regenerated or obtained from the project authors before running the complete evaluation pipeline.

## Setup

### Requirements

- Python 3.10 or later recommended
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- SciPy

Install dependencies:

```bash
git clone <YOUR_REPOSITORY_URL>
cd confidence-selective-prediction
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

The CIFAR-10 dataset is downloaded by the data-loader code when it is not already present. The scripts below use `data/` as the dataset root.

## Running the pipeline

Run the stages from the repository root so that the relative paths resolve correctly.

### 1. Train the model

```bash
python -c "from src.train import train; train(data_root='data')"
```

This trains the SmallCNN and writes the best checkpoint to `models/cnn_best.pt`, along with the training log and training-curve figure.

### 2. Generate shifted test data

```bash
python -c "from src.shifts import generate_all; generate_all(data_root='data')"
```

This creates the clean and shifted test tensors under `data/shifted_test/`.

### 3. Run inference

```bash
python -c "from src.inference import run_inference; run_inference(ckpt_path='models/cnn_best.pt', data_root='data', shifted_dir='data/shifted_test')"
```

This generates calibration and test prediction CSVs, together with the logits needed for temperature scaling.

### 4. Fit temperature scaling

```bash
python -c "from src.temp_scaling import run_temperature_scaling; run_temperature_scaling()"
```

The temperature is fitted on calibration logits and then applied to all test conditions.

### 5. Run selective-prediction analysis

```bash
python -m src.run_analysis
```

This computes calibration-derived thresholds and evaluates the selection policies across the test conditions. The resulting metrics are saved under `results/metrics/`.

> **Note:** The complete pipeline requires the intermediate model checkpoint, shifted tensors and logits generated by the preceding stages. If you only want to inspect the committed results and plots, you do not need to rerun training.

## Reproducibility and evaluation safeguards

The implementation uses seed `42` for the data split and experiment utilities. The evaluation design follows these safeguards:

- The official CIFAR-10 test set is not used to fit the temperature or select thresholds.
- Temperature scaling is fitted using calibration logits only.
- Selection thresholds are computed using clean calibration confidences only.
- The same temperature and thresholds are applied across all test conditions.
- Coverage drift under distribution shift is reported as an outcome rather than hidden through test-time threshold adjustment.

## Limitations

- The study uses one CNN architecture and CIFAR-10; results may not generalize to other datasets, model families or real-world distribution shifts.
- The evaluated corruptions are synthetic and represent only a subset of possible distribution changes.
- Temperature scaling is a global scalar calibration method and does not guarantee calibration under distribution shift.
- Thresholds are calibrated on a finite clean calibration set; achieved coverage can differ from the target even before considering distribution shift.
- The experiments evaluate predictive behaviour and abstention, not the downstream cost of abstention in a deployed application.



## License

No license is currently specified. Add a license file if you intend to permit reuse, modification or redistribution.
