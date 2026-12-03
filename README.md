<div align="center">

# Data-Efficient Vision Under Shift

**Which CIFAR-10 images are worth labeling when the images seen at inference may be noisy, blurred or compressed?**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Frozen_encoders-EE4C2C?logo=pytorch&logoColor=white)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-087E83)](#dataset-and-label-budgets)

[Findings](#key-findings) · [Experiments](#experiments) · [Error analysis](#error-analysis) · [Run in PyCharm](#run-in-pycharm)

</div>

## Overview

This study compares three ways to spend a limited labeling budget. Random sampling provides a reference. Entropy sampling asks for labels where the classifier is most uncertain. Core-set sampling chooses images that cover different parts of the encoder’s feature space. Frozen ImageNet features and a logistic regression head make it possible to repeat each comparison with five different starting sets.

## Key findings

- **The best selection policy depended on the corruption.** With noise-augmented ResNet18 training and a 20% label budget, Entropy led on clean images (0.8339 macro-F1). Random led at Gaussian noise σ = 0.12 (0.4496), and Core-set led under one-pixel blur (0.4534).
- **Training with noise had the largest effect on noisy images.** At σ = 0.12, adding a mildly noisy training view raised Random’s macro-F1 by 34.37 percentage points. Switching from Entropy to Random under the same augmented training recipe gained 4.51 points.
- **Aggregate scores hid a systematic error.** In an exploratory ResNet18 run, the classifier labeled 497 of 1,000 noisy automobiles as birds. Only 32 retained the correct label.

![Core-set comparison](assets/14.compare_coreset_sampling/coreset_sampling_20261203_170559_914537/coreset_comparison.png)

*Mean validation macro-F1 across five acquisition seeds. Each panel starts with the same clean images. Lower JPEG quality means stronger compression.*

## Dataset and label budgets

The downstream classifier recognizes eight CIFAR-10 classes: airplane, automobile, bird, cat, deer, dog, frog and horse. Ship and truck are held out for a separate semantic out-of-distribution (OOD) check. Noise, blur and JPEG compression preserve the original class labels. [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

Of the 40,000 eligible training images, 400 form a fixed validation set. Their labels count toward every budget. All policies share the same 1,600 starting labels within each seed.

| Total budget | Labels available | Used for fitting | Reserved for validation |
|---|---:|---:|---:|
| 5% | 2,000 | 1,600 | 400 |
| 10% | 4,000 | 3,600 | 400 |
| 20% | 8,000 | 7,600 | 400 |
| 100% | 40,000 | 39,600 | 400 |

Acquisition uses clean images. A frozen ResNet18 or MobileNetV3-Small extracts ImageNet-1K V1 features. Logistic regression (C = 1) is fitted on the selected labels. Macro-F1 gives equal weight to each class. Paired comparisons use the same seed, validation images and corrupted views. [Evaluation protocol](evaluation_protocol.md)

## Experiments

### Does uncertainty sampling improve the baseline?

At the 20% budget, Entropy improved clean macro-F1 for both encoders. On noisy images, the ResNet18 difference ranged from −8.15 to +6.86 percentage points across seeds. MobileNetV3-Small achieved the highest mean clean and noisy macro-F1 among these four clean-trained configurations.

| Encoder | Selection | Clean validation | Noisy validation | Clean ECE | Noisy ECE |
|---|---|---:|---:|---:|---:|
| ResNet18 | Random | 0.8195 | 0.1067 | 0.1126 | 0.6664 |
| ResNet18 | Entropy | 0.8474 | 0.1058 | 0.0865 | 0.6300 |
| MobileNetV3-Small | Random | 0.8591 | 0.2514 | 0.0554 | 0.3968 |
| MobileNetV3-Small | Entropy | 0.8779 | 0.2641 | 0.0511 | 0.3901 |

ECE measures the gap between confidence and observed accuracy across ten confidence bins. Lower is better.

<details>
<summary>View the validation baseline figure</summary>

![Validation macro-F1 at 20% total labels, averaged over five acquisition seeds](assets/10.run_validation_baselines/validation_baselines_20261120_024839_285519/validation_macro_f1.png)

</details>

### 11–12 · Separate the effect of training noise from the choice of labels

Stage 11 kept the Entropy selections fixed and added one Gaussian-noise view (σ = 0.06) per training image. The clean and noisy views each received half weight. At validation σ = 0.12, macro-F1 rose from 0.1042 to 0.4048, with gains in all five seeds. Clean macro-F1 fell from 0.8468 to 0.8349.

Stage 12 refitted both selection policies under both training recipes. The table uses only those matched fits.

| Selection | Training views | Clean macro-F1 | Noisy macro-F1 (σ = 0.12) |
|---|---|---:|---:|
| Random | Clean | 0.8195 | 0.1059 |
| Random | Clean + noise | 0.8226 | 0.4496 |
| Entropy | Clean | 0.8474 | 0.1049 |
| Entropy | Clean + noise | 0.8339 | 0.4045 |

Random with augmentation outperformed Entropy with augmentation on noisy validation in every seed. Entropy retained a 1.13-point mean advantage on clean validation.

<details>
<summary>View the paired results for stages 11 and 12</summary>

![Training with mild noise](assets/11.compare_clean_and_noise_augmented_training/noise_augmented_training_20261202_182607_844290/paired_f1_change.png)

![Sampling with matched augmentation](assets/12.compare_sampling_with_noise_augmentation/sampling_with_augmentation_20261202_191102_189641/paired_sampling_effect.png)

</details>

### 13 · Does training with noise also help under blur and compression?

The same fitted heads were evaluated at three severities per corruption. For Random, noise training gained 34.37 macro-F1 points at Gaussian σ = 0.12, 3.71 points at a blur radius of one pixel and 3.87 points at JPEG quality 40. All corruptions were applied at the original 32 × 32 resolution before encoder preprocessing.

![Transfer across corruptions](assets/13.evaluate_corruption_transfer/corruption_transfer_20261203_004004_582598/corruption_curves.png)

### 14 · Does selecting for diversity help?

Core-set repeatedly selected the image farthest from its nearest labeled neighbor in normalized feature space. It used the same starting labels, final budget and augmented training recipe as the comparison policies. At σ = 0.12, all five seeds ranked Random first, Core-set second and Entropy third. At JPEG quality 15, Core-set beat Entropy in every seed.

<details>
<summary>View all ten conditions · five-seed mean macro-F1</summary>

| Validation condition | Random | Entropy | Core-set |
|---|---:|---:|---:|
| Clean | 0.8226 | **0.8339** | 0.8297 |
| Gaussian noise σ = 0.06 | 0.6883 | 0.6698 | **0.6919** |
| Gaussian noise σ = 0.12 | **0.4496** | 0.4045 | 0.4303 |
| Gaussian noise σ = 0.18 | **0.2159** | 0.1581 | 0.1883 |
| Blur radius 0.5 px | 0.7564 | **0.7849** | 0.7722 |
| Blur radius 1 px | 0.4164 | 0.4307 | **0.4534** |
| Blur radius 1.5 px | 0.1760 | **0.2001** | 0.1884 |
| JPEG quality 75 | 0.7034 | **0.7187** | 0.6990 |
| JPEG quality 40 | 0.5941 | **0.6183** | 0.6163 |
| JPEG quality 15 | 0.3888 | 0.4002 | **0.4107** |

</details>

## Error analysis

The early benchmark paired each of the 8,000 known-class test images with a noisy version of itself. With 2,000 random labels, ResNet18 macro-F1 fell from 0.7868 to 0.1467 at σ = 0.12. At 8,000 training labels, the Entropy run for seed 11 assigned 93.41% of noisy images to just two classes, bird and cat. Together those classes accounted for 25% of the images.

![Paired confusion matrices for ResNet18 with entropy sampling](assets/07.analyze_prediction_errors/prediction_errors_20261120_022343_139274/resnet18_Entropy_11_20/confusion_matrices.png)

The exploratory runs also evaluated OOD detection on 2,000 held-out ship and truck images. That experiment asks whether the classifier can recognize an unfamiliar class. The corruption experiments above measure whether it can still classify a familiar one.

## Reproducibility and scope

- Replaying the 20% exploratory ResNet18 Random run from its saved training IDs reproduced all 12 reported metrics to within 8.33 × 10⁻¹⁷ on the recorded setup.
- The five acquisition seeds share 400 validation images and the same corrupted views. Their spread describes sensitivity to label selection. The official test split was inspected during early development, so it cannot serve as an untouched final evaluation.
- The early benchmark spent its whole budget on training. The validation protocol reserves 400 labels. Stages 11–14 cover one encoder, one label budget and synthetic corruptions. Performance under naturally occurring shifts remains open.

## Run in PyCharm

1. Open the repository root as a PyCharm project. Select an environment with compatible PyTorch and torchvision builds, NumPy, pandas, SciPy, scikit-learn, Pillow and Matplotlib. The validation run used Windows 11, Python 3.12 and an RTX 5070 Laptop GPU with CUDA 12.8.
2. Right-click `00.check_gpu.py` and select **Run**. Run `01.explore_cifar10.py` to download and inspect CIFAR-10. The first feature extraction also downloads the pretrained weights.
3. For a fresh run, execute `03.compare_models_and_budgets.py` to generate the baseline IDs used by stage 09. Select the matching source folder in the settings at the top of each dependent script. Run stage 09 to prepare the split and stage 10 to save the validation baselines and selected IDs.
4. Run stages 11–14 using the same split and the stage 10 selections. Stage 14 also reads the matching stage 13 results. Tables and IDs are written under `results/`. Figures are grouped under `assets/<script name>/<run ID>/`.

<details>
<summary>Script index · stages 00–14</summary>

| File | Purpose | Output |
|---|---|---|
| 00.check_gpu.py | Check the interpreter, CUDA and GPU computation | GPU name and test calculation in the Run window |
| 01.explore_cifar10.py | Inspect the dataset and display one example per class | cifar10_examples.png and class counts |
| 02.run_first_baseline.py | Run the first clean/noisy comparison | results/baseline_&lt;timestamp&gt;/baseline_scores.csv and selected_train_ids.npy |
| 03.compare_models_and_budgets.py | Compare two encoders, two selection policies and four budgets | results/comparison_&lt;timestamp&gt;/metrics.csv, training-ID files and environment.json |
| 04.reproduce_resnet18_baseline.py | Replay the saved 20% ResNet18 selection | Metric-by-metric comparison |
| 05.inspect_image_pipeline.py | Check paired preprocessing and noise | Image previews and pixel audit |
| 06.export_image_predictions.py | Export paired test predictions at seed 11 and 20% labels | Per-image labels, predictions and probabilities |
| 07.analyze_prediction_errors.py | Identify class confusions under noise | Confusion matrices and class-level error summaries |
| 08.summarize_paired_results.py | Compare Entropy and Random within each seed using the saved comparison CSV | paired_by_seed.csv, paired_summary.csv and paired_differences.png |
| 09.prepare_validation_split.py | Create or verify the shared validation and acquisition IDs | results/validation_split_v1/ |
| 10.run_validation_baselines.py | Fit Random, Entropy and the full-pool references on the split from script 09 | Validation metrics, paired summaries, predictions, selected IDs and run details |
| 11.compare_clean_and_noise_augmented_training.py | Training with mild noise | Per-seed F1 and ECE, paired F1 changes |
| 12.compare_sampling_with_noise_augmentation.py | Sampling with matched augmentation | Matched policy differences and summary |
| 13.evaluate_corruption_transfer.py | Transfer across corruptions | Per-condition metrics and paired augmentation gains |
| 14.compare_coreset_sampling.py | Core-set comparison | Selected IDs, selection times and paired policy differences |

</details>

## Repository guide

| Path | Contents |
|---|---|
| `00.*.py` – `14.*.py` | Numbered experiment and analysis scripts |
| `cifar10_data.py`, `image_features.py` | Data loading, pretrained encoders and image transformations |
| `evaluation_metrics.py`, `figure_assets.py`, `gpu_check.py` | Scoring, figure export and device checks |
| `evaluation_protocol.md` | Split definition, budget accounting and comparison rules |
| `data/`, `results/`, `assets/` | Local dataset, experiment outputs and figures |

**Maintainer** · [Mehdi Hashemi](https://github.com/mehdi-hashemi-01)
