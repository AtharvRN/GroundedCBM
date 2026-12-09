# Training and Classification

Run from the repository root. The same commands support CUB, ImageNet,
Places365, and PartImageNet++; select the matching config in `configs/`.

## Dataset downloads and annotations

For training or dataset-level evaluation, obtain the dataset selected by your config.

| Dataset | What to download |
| --- | --- |
| [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) (Wah et al., 2011) | Download and extract `CUB_200_2011.tgz`. Keep the images and the supplied train/test split together. |
| [ImageNet-1K](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) (ILSVRC 2012) | Download the training images, validation images, and development kit (validation labels). |
| [Places365](https://places2.csail.mit.edu/download.html) (Zhou et al., 2017) | Request **Places365-Standard**: training images, validation images, and file lists with scene labels. |
| [PartImageNet++](https://huggingface.co/datasets/lixiao20/PartImageNetPP) | Download the human part annotations from Hugging Face and the corresponding images from ImageNet-1K. Human masks and detector boxes are separate inputs. |

**Grounding DINO annotations.** SpG-CBM learns its spatial maps from concept
boxes, not just image labels. For CUB, ImageNet, and Places365, start with the
annotations listed under “Training Pipeline” in the
[VLG-CBM repository](https://github.com/Trustworthy-ML-Lab/VLG-CBM). For missing images or a different concept
list, follow its “Annotation Generation” instructions. For PartImageNet++,
download the [released annotations](https://huggingface.co/datasets/Trustworthy-ML-Lab-UCSD/SpG-CBM-annotations)
or use the [part annotation workflow](#generate-partimagenet-boxes) below.

### Download PartImageNet++ boxes

The released annotations contain detector boxes, the exact paper splits and
the ordered 783-concept vocabulary. Install the Hugging Face CLI and run:

```bash
hf download Trustworthy-ML-Lab-UCSD/SpG-CBM-annotations --repo-type dataset --local-dir annotations/partimagenetpp
gzip -dk annotations/partimagenetpp/train.jsonl.gz annotations/partimagenetpp/test.jsonl.gz
ln -s /path/to/imagenet/train annotations/partimagenetpp/images
python -m spatial_cbm.training prepare --dataset partimagenetpp --source annotations/partimagenetpp/train.jsonl --test-source annotations/partimagenetpp/test.jsonl --concepts annotations/partimagenetpp/concepts.txt --split annotations/partimagenetpp/split.json --output prepared/partimagenetpp
```

Both partitions use images from the original ImageNet training directory.
The annotations do not include images or human part masks.

### Generate PartImageNet++ boxes

**Build the manifests.** Point `--parts` to the extracted PartImageNet++
directory containing `category_name.json` and `json/<WNID>.json`. Point
`--images` to the ImageNet training directory containing `<WNID>/*.JPEG`.

```bash
DATA=manifests/partimagenetpp
python -m spatial_cbm.partimagenet_inputs manifest \
  --parts /data/PartImageNetPP \
  --images /data/imagenet/train \
  --output "$DATA"
```

Prompts are the generic parts for the image's known class (for example,
`bald eagle wing` becomes `wing`), not the parts marked present in that
image. The last 10% of each class in metadata order form the held-out test
set; 5% of the remaining pool is reserved for internal validation (seed 42).

**Generate the boxes.** Install the upstream `IDEA-Research/GroundingDINO`
package in the annotation environment and use a matching detector config
and trusted weights. The example uses Swin-B; its BERT tokenizer and encoder
must also be available. The detector runs on CUDA by default.

```bash
python -m spatial_cbm.partimagenet_inputs annotate \
  --manifest-dir "$DATA" \
  --config /path/to/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py \
  --weights /path/to/groundingdino_swinb_cogcoor.pth
```

Use one writer per manifest directory. Rerun the same command to resume.
Each image gets a JSON file with its ID, confidence scores and original-image
pixel boxes (or an empty list for no detections). The default score cutoff
is 0.15. A different detector or cutoff requires a fresh manifest directory.

**Prepare for training.** The detector queries the raw metadata vocabulary
(785 prompts). For the paper model, prepare the data using its ordered
783-concept bank and normalize the detector labels to match:

```bash
python -m spatial_cbm.training prepare \
  --dataset partimagenetpp \
  --source "$DATA/train.jsonl" \
  --test-source "$DATA/test.jsonl" \
  --concepts concepts/partimagenetpp_paper.txt \
  --concept-names vlg \
  --split "$DATA/split.json" \
  --output prepared/partimagenetpp
```

To train on the raw prompts instead, use `--concepts "$DATA/concepts.txt"`
without `--concept-names vlg`. Use `configs/partimagenetpp.yaml` for
detector-supervised training. These
generated boxes are not human labels and are not a substitute for human masks
when evaluating localization against ground truth.

## Prepare Data

Choose the dataset config first. ImageNet uses the torchvision weights preset
in its config. For Places365, set `model.checkpoint` to your Places365 backbone;
for PartImageNet++, set it to the matching trained backbone (see
[`partimagenetpp_backbone.yaml`](../configs/partimagenetpp_backbone.yaml)).
For CUB retraining, obtain `resnet18_cub-2333-200d8b9c.pth.zip` from
`osmr/imgclsmob` release `v0.0.344`, place it under `weights/`, and run:

```bash
python -m spatial_cbm.cub_inputs backbone --archive weights/resnet18_cub-2333-200d8b9c.pth.zip --output weights/cub_resnet18.pt
```

For CUB, extract the image archive and the two annotation folders. For the **published
VLG archive**, use `cub_train` for training and `cub_val` for the official
held-out CUB test partition:

```bash
CUB=/data/CUB_200_2011
BOXES=/data/annotations
python -m spatial_cbm.cub_inputs manifest --root "$CUB" --partition train \
  --annotations "$BOXES/cub_train" --output manifests/cub-train.jsonl
python -m spatial_cbm.cub_inputs manifest --root "$CUB" --partition test \
  --annotations "$BOXES/cub_val" --output manifests/cub-test.jsonl
python -m spatial_cbm.training prepare --dataset cub --cub-root "$CUB" \
  --source manifests/cub-train.jsonl --test-source manifests/cub-test.jsonl \
  --concepts concepts/cub_filtered.txt --concept-names vlg --output prepared/cub --seed 6885
```

Expect **5,994 training-pool and 5,794 test images**. VLG numbered its files
in RGB-only ImageFolder order, not CUB image-ID order. The converter checks
that split's ordered filename hash, complete index range, and the hash of
the original JSON contents in index order. Eight
additional detector records are bundled for the omitted grayscale images;
each is matched to the original image by SHA-256. The upstream JSONs contain
no image identity; use the unmodified archive. Swapped or edited files are
rejected. For fresh annotations
generated on **all** images, pass the exact split directory used by the
generator with `--imagefolder`; the converter checks image bytes and coverage.

`--concept-names vlg` normalizes detector phrases and removes aliases **before**
assigning model channels. The supplied CUB source list gives 685 channels,
not the 671-channel historical bank. Preparation reports matched and
out-of-vocabulary detections by split; class-name detections outside the bank
are expected. Keep the resulting `concepts.txt` and split with the checkpoint.
Never change an existing checkpoint's channel order. For literal concept or
CLIP prompt strings, use the default `--concept-names exact`.

For another dataset, use `python -m spatial_cbm.training manifest --help` or
provide train/test JSONL files directly. Image paths are relative to the
manifest; boxes must declare their units. An empty list means the detector
returned no concepts, not that the annotation is missing:

```json
{"id":"bird/001.jpg","image":"images/bird/001.jpg","class_id":0,"detections":[{"concept":"black bill","confidence":0.91,"box":[0.2,0.1,0.4,0.3],"coordinates":"normalized_xyxy"}]}
```

Preparation saves an internal validation split. Reuse the same prepared
directory across methods and seeds; never use test images for validation.

## Train and Evaluate

Set the prepared-data, backbone checkpoint, node-local cache, and output paths
in the config first. Use a separate output directory per method and seed.

```bash
CONFIG=configs/cub.yaml
python -m spatial_cbm.training check --config "$CONFIG"
python -m spatial_cbm.training train --config "$CONFIG"
python -m spatial_cbm.training calibrate --config "$CONFIG"
python -m spatial_cbm.training evaluate --config "$CONFIG"
```

Add `--resume` to `train` after an interruption. Minimum validation loss selects
`best.pt`; calibration uses validation only. Test results are in `test_metrics.json`.
For PartImageNet++ human supervision, use `partimagenetpp_human.yaml` and prepare
human-annotated manifests with `--supervision human`.

Concept metrics following Table 3's definitions are `concept_ap` and
`concept_macro.{precision,recall,f1}` in `test_metrics.json`. AP and macro scores
average concepts with test positives. Each concept threshold maximizes its own
validation F1 (highest threshold on ties). Concepts with no validation positives
always predict absent; all-positive concepts always predict present. The
`concept_macro.micro` field reports pooled scores at those same thresholds;
`concept` retains the separate, single-threshold micro-F1 protocol for comparison.
Archive legacy micro-only calibration/results JSON before recalibrating; the
new evaluator will not silently relabel old results as macro scores.
Metrics use the prepared annotations: GDINO targets give proxy scores, not
independent human-label results. The human-supervision config is a training
ablation, not a switch that reproduces Table 3's detector-trained comparison.

## Classification: ACC@NEC5 and AVGACC

Set `RUN` to the config's `training.output`:

```bash
RUN=runs/cub/seed42
python -m spatial_cbm.training export --config "$CONFIG"
python -m spatial_cbm.training.classifier --artifact_dir "$RUN" \
  --output_dir "$RUN/nec" --device cuda --seed 42 --saga_workers 0 \
  --table_device cuda --cache_features_device cuda_preserve_sampler \
  --n_iters 1000 --max_glm_steps 150 --lam_max 0.1 --epsilon 0.00001 --skip_train_eval
python -m spatial_cbm.training classify --config "$CONFIG" --classifier-dir "$RUN/nec"
```

Defaults evaluate NEC values 5, 10, 15, 20, 25, and 30. Results are saved to
`$RUN/nec/classification_test.json`. Change the classifier seed for additional runs.

## Inference

**Export your trained model.** After fitting the NEC classifier above, export
the CUB model once:

```bash
MODEL="$RUN/inference-nec5.pt"
python -m spatial_cbm.inference export --run "$RUN" --nec 5 \
    --classes concepts/cub_classes.txt --output "$MODEL"
```

For other datasets, use the class list in training ID order or omit
`--classes` to return numeric IDs. If you moved the original backbone file,
pass `--backbone /path/to/backbone.pt`. The default export includes the
ResNet-18 or ResNet-50 backbone and can be used offline.

**Test a labeled set.** Create `test.jsonl` with one image and its zero-based
class ID per line. Image paths are relative to the manifest:

```jsonl
{"image":"images/example.jpg","class_id":0}
```

```bash
python -m spatial_cbm.inference evaluate --checkpoint "$MODEL" --manifest test.jsonl
```

This reports top-1 and top-5 accuracy as fractions for the supplied images,
using the classifier already in the bundle. It does not refit NEC. Both
`predict` and `evaluate` run on CPU by default; add `--device cuda` for a GPU.
For single images, `--maps-dir` writes native spatial logits (`.npy`) and a
PNG overlay for each returned concept. Brighter shading means higher activation
within that map; it is not a calibrated segmentation mask.

For an ImageNet-1K run trained with torchvision ResNet-50 `IMAGENET1K_V1`,
use `--compact-imagenet` to omit the public backbone and store the concept
head in FP16. The NEC readout and normalization stay in FP32. For offline
inference, first place the original `resnet50-0676ba61.pth` in
`checkpoints/` under `torch.hub.get_dir()`. Other ResNet-50 presets are not
interchangeable. PartImageNet++ requires its own trained backbone.

## Baselines

Choose a config in `configs/baselines/`, edit its paths, and use the same
training and classification commands above. VLG-CBM needs no teacher cache.
LF-CBM and SALF-CBM require OpenAI CLIP and a local CLIP checkpoint:

```bash
# Install from a local checkout of the openai/CLIP repository.
python -m pip install /path/to/CLIP
CONFIG=configs/baselines/lf_cbm.yaml
python -m spatial_cbm.training teacher --config "$CONFIG"
python -m spatial_cbm.training train --config "$CONFIG"
```

Teacher preparation also accepts `--resume`. Fit the classifier using
`python -m spatial_cbm.workflow classify --config "$CONFIG"`. SALF-CBM training is a reconstruction
of the published method, not the original training implementation.

## Paper Settings

Use the same prepared splits and exact vocabulary across methods.
`concepts/partimagenetpp_paper.txt` is the final PartImageNet++ bank.
Do not assume the source vocabularies are the final paper's filtered banks
(671 CUB, 4,306 ImageNet, 2,534 Places365, 783 PartImageNet++).
Keep the prepared `concepts.txt` and split hashes with each reported model.
Disable baseline vocabulary filtering with `training.filter_concepts: false`
for a matched comparison.

The current paper uses residual fusion `g + 0.1s` except on PartImageNet++, where
`model.fusion: convex` and `model.alpha: 0.75` mean `0.75g + 0.25s`.
The dataset templates now reflect the paper's stated training budgets. Places365
uses the archived 10-epoch AdamW/cosine KL+BCE recipe; PartImageNet++ uses the
archived convex recipe. ImageNet's template uses the manuscript's 20-epoch
budget, not the longer histories of some existing checkpoints. Do not resume an
old run with a changed recipe. CUB defaults to a 10% internal holdout (599 images);
pass `--fraction 0.05` to `prepare` for the other three datasets. Reuse the exact
saved split when comparing to an existing result.
ImageNet's main SALF-CBM result uses the authors' released checkpoint and stronger
backbone, not this repository's reconstructed SALF training recipe. Do not
replace its backbone at inference or label a reconstructed run as official.
Recipe templates do not include historical data, weights or exact cohorts.

## Optional ViT and Multiple GPUs

For a frozen CLIP ViT-B/16, set
`model.backbone: clip_vit_b16`, `model.stages: vit4812`, `model.weights: none`
and an explicit local `model.checkpoint` (OpenCLIP full/visual-only weights).
Use input size 224 and the native 14x14 grid. The global branch reads the
512-dimensional image embedding; spatial projections read patch tokens after
blocks 4, 8 and 12. CLIP normalization and bicubic resizing are automatic.
This option supports SpG-CBM only, not backbone fine-tuning or baseline heads.

For multi-GPU SpG concept training, set `training.device: cuda` and
`training.devices: 2`. `training.batch_size` is the total batch, not per GPU;
losses are computed after gathering. Checkpoint keys remain single-device
compatible. LF/SALF validation uses streaming full-cohort moments, without
materializing all spatial predictions on disk.
