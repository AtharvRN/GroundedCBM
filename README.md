# Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

**SpG-CBM** predicts which concepts are present in an image, shows where they
appear, and uses the concept scores to predict the class.

## Setup

Run the commands below from the repository root.

```bash
python -m pip install -r requirements-release.txt
```

## Examples

These examples use CUB. First [train the model and fit its classifier](#train-and-evaluate).
Then export it once. If you changed the output directory in the config, adjust
`RUN` to match.

```bash
RUN=runs/cub/seed42
MODEL="$RUN/inference-nec5.pt"

python -m spatial_cbm.inference export \
  --run "$RUN" \
  --classes concepts/cub_classes.txt \
  --output "$MODEL"
```

**Explain a prediction.** Print the predicted class and up to five positive
concept contributions. Save their heatmaps in `outputs/maps/`.

```bash
python -m spatial_cbm.inference predict \
  --checkpoint "$MODEL" \
  --image examples/Painted_Bunting_0008_16416.jpg \
  --maps-dir outputs/maps
```

**Try a spatial intervention.** Edit two concepts and compare the predictions
before and after. Each concept is paired with its mask below.

```bash
python -m evals.intervention_example \
  --checkpoint "$MODEL" \
  --image examples/Crested_Auklet_0036_794905.jpg \
  --concept "small stocky body"     --mask examples/stocky-body.png \
  --concept "black back and wings"  --mask examples/black-back-and-wings.png \
  --output outputs/intervention
```

To try another concept, use its exact name from your run's `$RUN/concepts.txt`.
Replace each `--concept` and `--mask` together: use one binary PNG per concept,
with the region marked in white on the image's 224 × 224 model center crop and
the background in black. Use one pair for a single edit or repeat the pair for multiple edits.

## Get the data

For training or dataset-level evaluation, obtain the dataset selected by your config.

| Dataset | What to download |
| --- | --- |
| CUB-200-2011 (Wah et al., 2011) | From CaltechDATA, extract `CUB_200_2011.tgz`. Keep the images and the supplied train/test split together. |
| ImageNet-1K (ILSVRC 2012) | From the official ImageNet challenge download page, obtain the training images, validation images, and development kit (validation labels). |
| Places365 (Zhou et al., 2017) | Request **Places365-Standard** from MIT Places: training images, validation images, and file lists with scene labels. |
| PartImageNet++ | Obtain the human part annotations from the Hugging Face dataset `lixiao20/PartImageNetPP` and the corresponding images from ImageNet-1K. Human masks and detector boxes are separate inputs. |

**Grounding DINO annotations.** SpG-CBM learns its spatial maps from concept
boxes, not just image labels. For CUB, ImageNet, and Places365, start with the
annotations listed under “Training Pipeline” in the VLG-CBM repository
(`Trustworthy-ML-Lab/VLG-CBM`; see Sources below). For missing images or a
different concept list, follow its “Annotation Generation” instructions.
PartImageNet++ is not supported by that generator out of the box: for
detector-supervised training, supply boxes for its own part vocabulary.

## Train and evaluate

[Prepare the dataset](spatial_cbm/README.md#prepare-data) and set the paths in
its config. The commands below use CUB; for another dataset, change the config
path in each command.

**Train the concept model.** Add `--resume` to continue an interrupted run.

```bash
python -m spatial_cbm.workflow train --config configs/cub.yaml
```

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

## CUB-70 Test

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

## More evaluations

- [Spatial intervention](evals/README.md#spatial-concept-intervention): measure how often region edits fix or harm predictions across a dataset.
- [VLM as a judge](evals/README.md#vlm-judge): calibrate on validation images, then score concept presence and localization on CUB, ImageNet, or Places365.

For LF-CBM, VLG-CBM, and SALF-CBM, see [baseline setup](spatial_cbm/README.md#baselines).
Configs are starting templates, not exact historical paper recipes; SALF-CBM
training is a paper-based reconstruction.

## Sources

- Concept vocabularies and detector annotations: Srivastava, Yan, and Weng, *VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance* (NeurIPS 2024).
- Label-free concept supervision: Oikarinen et al., *Label-free Concept Bottleneck Models* (ICLR 2023), repository `Trustworthy-ML-Lab/Label-free-CBM`.
- Spatial baseline: SALF-CBM (arXiv:2502.20134), repository `itaybenou/show-and-tell`.
- Sparse classifier fitting: GLM-SAGA (arXiv:2105.04857), repository `MadryLab/glm_saga`; see the [included license](glm_saga/LICENSE).
- Concept box detector: Grounding DINO, repository `IDEA-Research/GroundingDINO`.
- Image and text encoders for baseline supervision: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021), repository `openai/CLIP`.
- Backbones: `osmr/imgclsmob` (CUB pretrained weights), Torchvision (ResNet), and OpenCLIP (optional ViT).
- Datasets: [CUB-200-2011, ImageNet-1K, Places365, and PartImageNet++](#get-the-data).
