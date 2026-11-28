# Where Concepts Fire: Spatially Grounded Concept Bottleneck Models

**SpG-CBM** predicts which concepts are present in an image, shows where they
appear, and uses the concept scores to predict the class.

## Checkpoints

The supplementary archive includes two trained SpG-CBM checkpoints, each with
its fitted NEC-5 classifier. The weights are not stored in Git. To run the
examples from a clone, copy `spg-cbm/weights/` from the archive to `weights/`
at the repository root.

- **CUB-200-2011:** `weights/spg-cub-nec5.pt` includes the backbone and runs offline.
- **ImageNet-1K:** `weights/spg-imagenet-nec5.pt` includes our learned weights. On first use, torchvision downloads the ResNet-50 backbone used in training (`IMAGENET1K_V1`).

## Examples

Run these CUB examples from the repository root. To explain an ImageNet prediction, use the ImageNet checkpoint and your own image.

```bash
python -m pip install -r requirements-release.txt
```

**Explain a prediction**

```bash
mkdir -p outputs/example
python -m spatial_cbm.inference predict --checkpoint weights/spg-cub-nec5.pt \
    --image examples/Painted_Bunting_0008_16416.jpg --top-k 5 --maps-dir outputs/example/maps \
    | tee outputs/example/prediction.json
```

**Try a spatial intervention**

```bash
python -m evals.intervention_example --checkpoint weights/spg-cub-nec5.pt \
    --image examples/Crested_Auklet_0036_794905.jpg \
    --concept "small stocky body" --mask examples/stocky-body.png \
    --concept "black back and wings" --mask examples/black-back-and-wings.png \
    --output outputs/intervention
```

To try another concept, copy its name exactly from the checkpoint's
[CUB vocabulary](concepts/cub_nec5.txt) or [ImageNet vocabulary](concepts/imagenet_nec5.txt).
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

## Train SpG-CBM

[Prepare the dataset](spatial_cbm/README.md#prepare-data), then set the prepared-data,
backbone, cache, and output paths in its config. Choose the
config once; the commands below read the device, seed, and run directory from it.

```bash
CONFIG=configs/imagenet.yaml  # or cub.yaml, places365.yaml, partimagenetpp.yaml in configs/
python -m spatial_cbm.workflow train --config "$CONFIG"
RUN=$(python -m spatial_cbm.workflow run-dir --config "$CONFIG")
```

Add `--resume` to resume training. The selected checkpoint is `$RUN/best.pt`.

## Concept and Localization Evaluation

```bash
python -m spatial_cbm.workflow evaluate --config "$CONFIG"
```

Calibrates on internal validation data and writes test metrics to `$RUN/test_metrics.json`.

## Classification: ACC@NEC5 and AVGACC

```bash
python -m spatial_cbm.workflow classify --config "$CONFIG"
```

Exports features, fits the sparse classifiers, and writes accuracy at NEC 5, 10,
15, 20, 25, and 30 and their average to `$RUN/nec/classification_test.json`.

## CUB-70 Test

Use a CUB-trained model and its saved validation calibration. For the human part
masks, extract `AnnotationMasksPerclass.tar.xz` from the dataset repository
`hamedbehzadi/CUB70-PartSegmentationDataset` (Behzadi-Khormouji and Oramas,
WACV 2023). Point `--masks-root` to the extracted directory containing the
numbered class folders.

```bash
python -m evals.cub70 --config configs/cub.yaml \
  --mapping evals/cub70_assets/mapping.json --masks-root /data/CUB-70/AnnotationMasksPerclass \
  --output results/cub70.json
```

See the [mask format](evals/cub70_assets/README.md#inputs) for dataset layout.

## Spatial Concept Intervention

Correct up to five missed concepts using supplied region masks, keeping the
global branch and NEC classifier frozen (paper Experiment V):

```bash
python -m evals.intervention export --config "$CONFIG" \
  --head-dir "$RUN/nec" --feedback /data/feedback-test.json \
  --split test --output "$RUN"/intervention/test
python -m evals.intervention evaluate --export "$RUN"/intervention/test \
  --rule replace --output "$RUN"/intervention/results.json
```

Results include base/edited accuracy, percentage-point gain, and fixed/harmed
predictions over the full supplied cohort. See [feedback inputs and SALF-CBM
calibration](evals/README.md#spatial-concept-intervention). Evaluation of saved
exports is CPU-only; it does not rerun the backbone.

## VLM as a Judge

For CUB, ImageNet, or Places365, export validation examples for calibration and 100 test images for a pilot. The VLM exporter does not support PartImageNet++:

```bash
python -m evals.vlm export --config "$CONFIG" --head-dir "$RUN/nec" \
  --split validation --count 200 --output "$RUN"/vlm/val
python -m evals.vlm export --config "$CONFIG" --head-dir "$RUN/nec" \
  --split test --count 100 --output "$RUN"/vlm/test
```

Set `VLM_API_KEY`, `VLM_BASE_URL` (HTTPS API base URL), `JUDGE_MODEL`, and
`JUDGE_BACKEND` (the exact model ID returned by your provider), then run:

```bash
python -m evals.vlm calibrate --export "$RUN"/vlm/val \
  --base-url "$VLM_BASE_URL" --model "$JUDGE_MODEL" --expected-model "$JUDGE_BACKEND" \
  --output "$RUN"/vlm/calibration
python -m evals.vlm evaluate --export "$RUN"/vlm/test \
  --calibration "$RUN"/vlm/calibration/frozen_threshold.json \
  --base-url "$VLM_BASE_URL" --model "$JUDGE_MODEL" --expected-model "$JUDGE_BACKEND" \
  --output "$RUN"/vlm/evaluation
```

Results are saved under `$RUN/vlm/evaluation/`. Use distinct output paths
for different models or datasets. More options: [evaluation guide](evals/README.md).

For LF-CBM, VLG-CBM, and SALF-CBM, see [baseline setup](spatial_cbm/README.md#baselines).
Configs are starting templates, not exact historical paper recipes; SALF-CBM
training is a paper-based reconstruction.

## Sources

- Concept vocabularies and detector annotations: Srivastava, Yan, and Weng, *VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance* (NeurIPS 2024).
- Label-free concept supervision: Oikarinen et al., *Label-free Concept Bottleneck Models* (ICLR 2023), repository `Trustworthy-ML-Lab/Label-free-CBM`.
- Spatial baseline and official ImageNet checkpoint: SALF-CBM (arXiv:2502.20134), repository `itaybenou/show-and-tell`.
- Sparse classifier fitting: GLM-SAGA (arXiv:2105.04857), repository `MadryLab/glm_saga`; see the [included license](glm_saga/LICENSE).
- Concept box detector: Grounding DINO, repository `IDEA-Research/GroundingDINO`.
- Image and text encoders for baseline supervision: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021), repository `openai/CLIP`.
- Backbones: `osmr/imgclsmob` (CUB pretrained weights), Torchvision (ResNet), and OpenCLIP (optional ViT).
- Datasets: [CUB-200-2011, ImageNet-1K, Places365, and PartImageNet++](#get-the-data).
