# Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

**Official implementation of _Where Concepts Fire: Spatially Grounded Concept Bottleneck Models_.** [Project Website (Coming Soon)](https://example.com/spg-cbm) | [arXiv (Coming Soon)](https://arxiv.org/)

- **SpG-CBM** learns concept-specific heatmaps from Grounding DINO box supervision and combines them with global concept predictions.
- It produces class predictions, concept contributions, and spatial explanations in one forward pass, without a detector at inference time.
- Users can correct a prediction by editing the spatial maps of individual concepts.

<p align="center">
  <img src="assets/figure1.png" width="100%" alt="Figure 1: spatial concept localization comparison and benchmark results">
</p>

## Table of Contents

- [Setup](#setup)
- [Quick Start](#quick-start)
- [Training](#training)
  - [Overview](#overview)
  - [Annotation Generation (Optional)](#annotation-generation-optional)
  - [Training Pipeline](#training-pipeline)
  - [Evaluate trained models](#evaluate-trained-models)
- [Results](#results)
- [Sources](#sources)
- [Cite this work](#cite-this-work)

## Setup

Run the commands below from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Quick Start

For a trained CUB model, export the NEC=5 classifier and concept model
as a standalone checkpoint (skip this step if you already have one):

```bash
python -m spatial_cbm.inference export \
  --run runs/cub/seed42 --nec 5 \
  --classes concepts/cub_classes.txt \
  --output weights/spg-cub-nec5.pt
```

Explain an example prediction:

```bash
python -m spatial_cbm.inference predict \
  --checkpoint weights/spg-cub-nec5.pt \
  --image examples/Painted_Bunting_0008_16416.jpg \
  --top-k 5 --maps-dir outputs/example/maps
```

Try a spatial concept intervention:

```bash
python -m evals.intervention_example \
  --checkpoint weights/spg-cub-nec5.pt \
  --image examples/Crested_Auklet_0036_794905.jpg \
  --concept "small stocky body" --mask examples/stocky-body.png \
  --concept "black back and wings" --mask examples/black-back-and-wings.png \
  --output outputs/intervention
```

The example images and masks are included. Model weights are not bundled;
train a model below and [export it for inference](spatial_cbm/README.md#inference).
The same inference commands work with exported models for other datasets.
See [concept vocabularies](concepts/) for available concept names.

## Training

### Overview

<p align="center">
  <img src="assets/overview.png" width="100%" alt="SpG-CBM architecture and training pipeline">
</p>

### Annotation Generation (Optional)

Use existing VLG-CBM annotations or generate concept boxes with Grounding DINO.
See [Dataset downloads and annotations](spatial_cbm/README.md#dataset-downloads-and-annotations)
and [PartImageNet++ annotation generation](spatial_cbm/README.md#generate-partimagenet-boxes).

### Training Pipeline

[Prepare the dataset](spatial_cbm/README.md#prepare-data) and set the paths in
its config. The commands below use CUB; for another dataset, change the config
path in each command. Training creates the directory set by `training.output`.

**Train the concept model.** Add `--resume` to continue an interrupted run.

```bash
python -m spatial_cbm.workflow train --config configs/cub.yaml
```

### Evaluate trained models

**Fit and evaluate the sparse classifiers.** Reports ACC@NEC5 and AVGACC in
`nec/classification_test.json` under the run directory.

```bash
python -m spatial_cbm.workflow classify --config configs/cub.yaml
```

**Evaluate concept prediction and localization.** Calibrates on validation
data and writes test scores to `test_metrics.json` in the run directory.

```bash
python -m spatial_cbm.workflow evaluate --config configs/cub.yaml
```

**CUB-70 localization test.**

Use a CUB-trained model and its saved validation calibration. For the human part
masks, extract `AnnotationMasksPerclass.tar.xz` from the dataset repository
`hamedbehzadi/CUB70-PartSegmentationDataset` (Behzadi-Khormouji and Oramas,
WACV 2023). Point `--masks-root` to the extracted directory containing the
numbered class folders.

```bash
python -m evals.cub70 \
  --config configs/cub.yaml \
  --mapping evals/cub70_assets/mapping.json \
  --masks-root /data/CUB-70/AnnotationMasksPerclass \
  --output results/cub70.json
```

See the [mask format](evals/cub70_assets/README.md#inputs) for dataset layout.

**Additional evaluations.**

- [Spatial intervention](evals/README.md#spatial-concept-intervention): measure how often region edits fix or harm predictions across a dataset.
- [VLM as a judge](evals/README.md#vlm-judge): calibrate on validation images, then score concept presence and localization on CUB, ImageNet, or Places365.

For LF-CBM, VLG-CBM, and SALF-CBM, see [baseline setup](spatial_cbm/README.md#baselines).
Configs are starting templates, not exact historical paper recipes; SALF-CBM
training is a paper-based reconstruction.

## Results

**Classification accuracy at NEC=5 (%)**

| Method | CUB-200 | ImageNet-1K | Places365 |
| --- | ---: | ---: | ---: |
| LF-CBM | 51.84 | 60.21 | 37.53 |
| SALF-CBM | 70.90 | 69.09 | 30.44 |
| VLG-CBM | 75.66 | 73.45 | 42.00 |
| SpG-CBM (Ours) | **76.17** | **74.56** | **45.97** |

**Concept localization against human-annotated parts (pixel AP, %)**

| Method | CUB-70 | PartImageNet++ |
| --- | ---: | ---: |
| LF-CBM | 7.34 | 26.54 |
| SALF-CBM | 7.54 | 25.24 |
| VLG-CBM | 3.56 | 26.93 |
| SpG-CBM (Ours) | **31.11** | **32.32** |

Means over three seeds (three classifier seeds for the released SALF-CBM
ImageNet model). SpG-CBM improves pixel AP over the strongest CBM baseline
by 23.57 and 5.39 percentage points on CUB-70 and PartImageNet++, respectively.

## Sources

- Concept vocabularies and detector annotations: Srivastava, Yan, and Weng, *VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance* (NeurIPS 2024).
- Label-free concept supervision: Oikarinen et al., *Label-free Concept Bottleneck Models* (ICLR 2023), repository `Trustworthy-ML-Lab/Label-free-CBM`.
- Spatial baseline: SALF-CBM (arXiv:2502.20134), repository `itaybenou/show-and-tell`.
- Sparse classifier fitting: GLM-SAGA (arXiv:2105.04857), repository `MadryLab/glm_saga`; see the [included license](glm_saga/LICENSE).
- Concept box detector: Grounding DINO, repository `IDEA-Research/GroundingDINO`.
- Image and text encoders for baseline supervision: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021), repository `openai/CLIP`.
- Backbones: `osmr/imgclsmob` (CUB pretrained weights), Torchvision (ResNet), and OpenCLIP (optional ViT).
- Datasets: [CUB-200-2011, ImageNet-1K, Places365, and PartImageNet++](spatial_cbm/README.md#dataset-downloads-and-annotations).

## Cite this work

```bibtex
@misc{nair2026spgcbm,
  title={Where Concepts Fire: Spatially Grounded Concept Bottleneck Models},
  author={Nair, Atharv and Yan, Ge and Weng, Tsui-Wei},
  year={2026}
}
```
