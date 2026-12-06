# TriCoFuse

## Preserve and Reconcile: Complementarity-Guided Tri-Stream Learning for PET-CT Lung Tumor Segmentation

This repository accompanies **TriCoFuse**, a complementarity-guided tri-stream network for PET-CT lung tumor segmentation.

[Introduction](#introduction) | [Framework](#framework) | [Environment](#environment) | [Datasets](#datasets) | [Usage](#usage) | [Results](#results) | [Citation](#citation)

> **Documentation status:** The method and results below follow the manuscript. Installation commands, training/evaluation entry points, checkpoint links, and citation metadata still require verification against the code release. Sections marked **TODO** must be completed before this README can serve as a reproduction guide.

## Introduction

PET and CT provide complementary but non-interchangeable evidence for tumor segmentation. PET is sensitive to metabolically active lesions but often produces spatially diffuse responses, whereas CT provides detailed anatomical structures with relatively weak tumor-to-background contrast. Their responses may also disagree because of respiratory motion, resolution differences, heterogeneous uptake, and ambiguous tumor boundaries.

**TriCoFuse follows a preserve-and-reconcile design:** modality-specific streams preserve PET and CT predictive evidence, while a dedicated fusion stream learns to reconcile their differences. The three predictions are jointly supervised and adaptively aggregated to produce the final segmentation.

The main contributions are:

- **Tri-stream learning:** jointly optimizing PET-specific, CT-specific, and multimodal predictions to preserve complementary evidence while learning cross-modal reconciliation.
- **Hierarchical complementarity guidance:** constructing stage-wise cross-modal representations and propagating high-level tumor semantics from deep to shallow stages.
- **Dual-branch reconciliation:** combining CT-conditioned local dynamic filtering with joint-channel state-space modeling to address local correspondence variations and cross-modal dependencies.

## Framework

![Overall architecture of TriCoFuse](figures/Network_structure.jpg)

*Overall architecture, reproduced from Figure 2 of the manuscript.*

### Three prediction streams

A parameter-shared, four-stage encoder processes PET and CT in separate forward passes. The default backbone is **VMamba-T**. Separate activations retain modality-dependent responses, while parameter sharing controls model capacity.

- **PET-specific stream:** uses VSS blocks to model the spatial context of diffuse metabolic responses.
- **CT-specific stream:** uses SS-Conv-SSM blocks to emphasize local anatomical structures.
- **Fusion stream:** combines hierarchical complementary guidance with modality-specific decoder representations.

Environment

Run the following commands from the repository root.

Create and activate the environment:

conda create -n TriCoFuse python=3.10
conda activate TriCoFuse

Install PyTorch with CUDA 11.8 support and the remaining dependencies:

pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

Install the selective_scan_cuda_core extension:

cd models/encoders/selective_scan
pip install .
cd ../../..

The manuscript reports training on **two NVIDIA RTX A6000 GPUs**. This is the experimental setup, not a verified minimum hardware requirement. Dependency versions and extension paths from other repositories should not be assumed to apply to TriCoFuse.

## Datasets

Experiments are conducted separately on **PCLT20K** and **STS** using the following image-pair splits reported in the manuscript:

| Dataset | Patients | Image pairs | Training pairs | Testing pairs |
| :--- | ---: | ---: | ---: | ---: |
| PCLT20K | 605 | 21,930 | 17,416 | 4,514 |
| STS | 51 | 2,409 | 1,941 | 468 |

For PCLT20K access, follow the dataset request instructions in the [official CIPA repository](https://github.com/mj129/CIPA#pclt20k). Please follow the data providers' access and usage terms.


## Usage

### Obtain the code

```bash
git clone https://github.com/xueshubao/TriCoFuse.git
cd TriCoFuse
```

### Pretrained backbone

Download the pretrained weights for the desired backbone. VMamba-T is used by default.
- VMamba-T: vssmtiny_dp01_ckpt_epoch_292.pth
- ResNet-50: resnet50-19c8e357.pth
- Swin-B: swin_base_patch4_window7_224_22k.pth
Before training, configure the checkpoint path for the selected backbone.

### Training



### Evaluation

Results are reported using **IoU**, **F1-score**, and **Accuracy**. The final prediction is the learned aggregation of the three streams.

**TODO — code verification required:** add the evaluation entry point, trained-checkpoint link, checkpoint argument, prediction-saving options, and exact metric/threshold settings. No unverified checkpoint URLs or executable training/evaluation commands are provided here.

## Results

The following model checkpoints and prediction maps were obtained using **VMamba-T** as the backbone.

| Dataset | Model checkpoint | Prediction maps |
| :--- | :--- | :--- |
| STS | [Download](https://pan.baidu.com/s/1eKNaU74bdYwEIj0yTUJ5kg?pwd=its3) · Code: `its3` | [Download](https://pan.baidu.com/s/1epIUPEG65UBrx5HJSt_1ZA?pwd=519w) · Code: `519w` |
| PCLT20K | [Download](https://pan.baidu.com/s/1kr6RnQV8W_m7EU-EnjUivQ?pwd=68jn) · Code: `68jn` | [Download](https://pan.baidu.com/s/1pnsrCLpody5xSTnMKeQQtQ?pwd=eajk) · Code: `eajk` |

All values below are **reported in the manuscript**, rather than reproduced by this README. IoU, F1-score, and Accuracy are percentages; higher is better. Parameter counts are in millions.

### Comparison with CIPA using VMamba-T

| Method | PCLT20K IoU | PCLT20K F1 | PCLT20K Acc | STS IoU | STS F1 | STS Acc | Params (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIPA* | 61.92 | 76.49 | 87.32 | 59.12 | 74.31 | **86.95** | 54.57 |
| **TriCoFuse** | **64.05** | **78.09** | **89.27** | **61.93** | **76.50** | 86.22 | 55.55 |
| Difference | +2.13 | +1.60 | +1.95 | +2.81 | +2.19 | -0.73 | +0.98 |

*CIPA results marked with an asterisk were obtained by retraining its publicly available implementation, as stated in Table 1 of the manuscript. Metric differences are **percentage points**. On STS, TriCoFuse improves IoU and F1-score, while Accuracy is **0.73 percentage points lower** than CIPA.*

### PCLT20K results with different backbones

| Method | Backbone | IoU (%) | F1 (%) | Acc (%) | Params (M) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| CIPA | ResNet-50 | 53.54 | 70.63 | 81.76 | 58.04 |
| TriCoFuse | ResNet-50 | 60.14 | 75.11 | 84.77 | 63.09 |
| CIPA | Swin-B | 62.82 | 77.17 | 86.84 | 121.22 |
| TriCoFuse | Swin-B | 63.40 | 77.60 | 87.71 | 144.58 |
| CIPA* | VMamba-T | 61.92 | 76.49 | 87.32 | 54.57 |
| TriCoFuse | VMamba-T | **64.05** | **78.09** | **89.27** | 55.55 |

### Ablation of CCP and DMR on PCLT20K

| CCP | DMR | IoU (%) | F1 (%) | Acc (%) | Params (M) |
| :---: | :---: | ---: | ---: | ---: | ---: |
| — | — | 61.06 | 75.82 | 85.21 | 37.23 |
| ✓ | — | 61.57 | 76.21 | 88.51 | 50.29 |
| — | ✓ | 62.21 | 76.70 | 85.85 | 42.49 |
| ✓ | ✓ | **64.05** | **78.09** | **89.27** | 55.55 |

### Qualitative comparison

![Qualitative comparison on PCLT20K](figures/Comparisonother.png)

*Figure 7 of the manuscript. Green, red, and blue indicate true-positive, false-positive, and false-negative regions, respectively.*

## Citation

If you use TriCoFuse in your research, please cite **Preserve and Reconcile: Complementarity-Guided Tri-Stream Learning for PET-CT Lung Tumor Segmentation**.

**TODO:** add the author-approved BibTeX entry and public paper link. The supplied manuscript is anonymized, so author names and publication status are not inferred here.

## Contact

For questions about TriCoFuse, please open an issue in this repository.

## Acknowledgments

We thank the authors of [VMamba](https://github.com/MzeroMiko/VMamba) for their visual state-space modeling work and the authors of [CIPA](https://github.com/mj129/CIPA) for the PCLT20K benchmark and public implementation. The CT-specific decoder adopts the SS-Conv-SSM design from **MedMamba**. We also acknowledge the providers of the datasets used in this study.

<!-- Before publication, add acknowledgments and preserve notices for any other code actually reused by this repository. -->


