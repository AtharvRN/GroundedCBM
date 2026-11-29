"""Export and use SpG-CBM ResNet inference checkpoints."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms as T

from .training.config import Model
from .training.data import digest
from .training.model import Backbone, ConceptHead


FORMAT = "spg-cbm-resnet-v1"
COMPACT_IMAGENET = "spg-cbm-imagenet-public-v1"
V1_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"{path.name} does not match the trained run")


def export(run, output, nec=5, backbone=None, classes=None, head_dir=None, compact_imagenet=False):
    run, output = Path(run), Path(output)
    heads = Path(head_dir) if head_dir else run / "nec"
    identity = json.loads((heads / "classifier_identity.json").read_text())
    best, norm = run / "best.pt", run / "final_layer_normalization.pt"
    check_file(best, identity["checkpoint_sha256"])
    check_file(norm, identity["normalization_sha256"])
    selected = torch.load(best, map_location="cpu", weights_only=False)
    protocol = selected["protocol"]
    config, data = protocol["config"], protocol["data"]
    model = Model(**config["model"])
    if model.method != "sg_cbm" or model.backbone not in {"resnet18", "resnet50"}:
        raise ValueError("This exporter supports SpG-CBM with ResNet-18 or ResNet-50")
    if compact_imagenet:
        recorded = protocol.get("backbone_sha256")
        if (model.backbone != "resnet50" or data["dataset"] != "imagenet" or not
                (recorded == V1_SHA256 or (not recorded and not model.checkpoint and model.weights == "IMAGENET1K_V1"))):
            raise ValueError("Compact ImageNet export requires the exact torchvision ResNet-50 IMAGENET1K_V1 backbone")
        if backbone:
            check_file(Path(backbone), V1_SHA256)
        model = replace(model, checkpoint="", weights="none")
    elif model.checkpoint or backbone:
        source = Path(backbone or model.checkpoint)
        check_file(source, protocol["backbone_sha256"])
        model = replace(model, checkpoint=str(source))
    elif model.weights == "none":
        raise ValueError("No trained backbone or torchvision weights preset recorded")
    vocab = run / "concepts.txt"
    check_file(vocab, data["files"]["concepts.txt"])
    concepts = vocab.read_text().splitlines()
    labels = (Path(classes).read_text().splitlines() if classes else
              [str(i) for i in range(data["classes"])])
    if len(labels) != data["classes"] or not all(labels):
        raise ValueError("Supply one class name per zero-based class ID, in order")
    encoder = Backbone(model, len(labels), data)
    # The original ResNet classifier is not part of the concept bottleneck.
    encoder.network.fc = torch.nn.Identity()
    head = ConceptHead(model, encoder.dims, len(concepts))
    head.load_state_dict(selected["model"])
    readout = {}
    for key, prefix in (("weight", "W"), ("bias", "b")):
        name = f"{prefix}_g@NEC={nec}.pt"
        if name not in identity["head_files"]:
            raise ValueError(f"Run has no fitted NEC-{nec} classifier")
        check_file(heads / name, identity["head_files"][name])
        readout[key] = load_tensor(heads / name).float()
    stats = load_tensor(norm)
    for key in ("mean", "std"):
        readout[key] = stats[key].float().reshape(-1)
    c, k = len(concepts), len(labels)
    for key, shape in dict(weight=(k, c), bias=(k,), mean=(c,), std=(c,)).items():
        if readout[key].shape != shape or not torch.isfinite(readout[key]).all():
            raise ValueError(f"Invalid {key} for {c} concepts and {k} classes")
    if (readout["std"] <= 0).any():
        raise ValueError("Concept standard deviations must be positive")
    bundle = dict(format=FORMAT, dataset=data["dataset"], epoch=selected["epoch"],
                  seed=config["training"]["seed"], nec=nec, classes=labels, concepts=concepts,
                  model=asdict(replace(model, checkpoint="", weights="none")),
                  resize=config["data"]["resize_size"], crop=config["data"]["input_size"],
                  head=head.state_dict(), readout=readout)
    if compact_imagenet:
        bundle.update(format=COMPACT_IMAGENET, backbone_sha256=V1_SHA256,
                      head={k: v.half() if v.is_floating_point() else v for k, v in bundle["head"].items()})
    else:
        bundle["encoder"] = encoder.state_dict()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        try:
            torch.save(bundle, stream)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


class Predictor(torch.nn.Module):
    """Forward takes preprocessed images and returns class logits, z-scores and native maps."""

    def __init__(self, checkpoint, device="cpu"):
        super().__init__()
        bundle = load_tensor(checkpoint)
        if bundle["format"] not in {FORMAT, COMPACT_IMAGENET}:
            raise ValueError("Expected an exported SpG-CBM checkpoint, not a training best.pt")
        cfg = Model(**bundle["model"])
        self.concepts, self.classes = bundle["concepts"], bundle["classes"]
        if bundle["format"] == COMPACT_IMAGENET:
            from torchvision.models import ResNet50_Weights
            if cfg.backbone != "resnet50" or bundle["backbone_sha256"] != V1_SHA256:
                raise ValueError("Unexpected public backbone for compact ImageNet model")
            cfg = replace(cfg, checkpoint="", weights="IMAGENET1K_V1")
            self.encoder = Backbone(cfg, len(self.classes), {})
            cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet50_Weights.IMAGENET1K_V1.url).name
            check_file(cached, V1_SHA256)
        else:
            self.encoder = Backbone(cfg, len(self.classes), {})
        self.encoder.network.fc = torch.nn.Identity()
        if bundle["format"] == FORMAT:
            self.encoder.load_state_dict(bundle["encoder"])
        self.head = ConceptHead(cfg, self.encoder.dims, len(self.concepts))
        self.head.load_state_dict(bundle["head"])
        for key, value in bundle["readout"].items():
            self.register_buffer(key, value)
        self.crop = T.Compose([T.Resize(bundle["resize"]), T.CenterCrop(bundle["crop"])])
        self.transform = T.Compose([self.crop, T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
        self.eval().to(device)

    def image(self, path):
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))

    def forward(self, images):
        out = self.head(self.encoder(images.to(self.weight.device)))
        z = (out["final_logits"].float() - self.mean) / self.std
        return F.linear(z, self.weight, self.bias), z, out["spatial_maps"]

    @torch.inference_mode()
    def predict(self, image, top_k=5, maps_dir=None):
        if top_k < 1:
            raise ValueError("top-k must be positive")
        logits, z, maps = self(self.image(image)[None])
        label = int(logits[0].argmax())
        contributions = z[0] * self.weight[label]
        values, indices = contributions.topk(min(top_k, len(self.concepts)))
        evidence = []
        if maps_dir:
            with Image.open(image) as img:
                crop = self.crop(img.convert("RGB"))
        for value, index in zip(values.tolist(), indices.tolist()):
            if value <= 0:
                break
            item = dict(concept_id=index, concept=self.concepts[index], contribution=value)
            if maps_dir:
                dest = Path(maps_dir) / f"concept-{index}.npy"
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.save(dest, maps[0, index].cpu().numpy())
                item["map"] = str(dest)
                native = maps[0, index]
                span = native.max() - native.min()
                unit = (native - native.min()) / span if span > 0 else torch.zeros_like(native)
                alpha = Image.fromarray((unit.cpu().numpy() * 160).astype("uint8")).resize(
                    crop.size, Image.Resampling.BILINEAR)
                overlay = dest.with_suffix(".png")
                Image.composite(Image.new("RGB", crop.size, "#ff4300"), crop, alpha).save(overlay)
                item["overlay"] = str(overlay)
            evidence.append(item)
        return dict(class_id=label, class_name=self.classes[label],
                    probability=float(logits.softmax(1)[0, label]), positive_concepts=evidence)

    @torch.inference_mode()
    def evaluate(self, manifest, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch-size must be positive")
        manifest = Path(manifest)
        k = min(5, len(self.classes))
        counts = torch.zeros(2, dtype=torch.long)
        images, labels, total = [], [], 0

        def score():
            logits, _, _ = self(torch.stack(images))
            hits = logits.topk(k, dim=1).indices.cpu() == torch.tensor(labels)[:, None]
            counts[:] += torch.stack([hits[:, 0].sum(), hits.any(1).sum()])
            images.clear()
            labels.clear()

        with manifest.open() as rows:
            for row in rows:
                if not row.strip():
                    continue
                entry = json.loads(row)
                label = entry["class_id"]
                if type(label) is not int or not 0 <= label < len(self.classes):
                    raise ValueError(f"Invalid class_id: {label}")
                images.append(self.image(manifest.parent / entry["image"]))
                labels.append(label)
                total += 1
                if len(images) == batch_size:
                    score()
        if not total:
            raise ValueError("No images in the evaluation manifest")
        if images:
            score()
        return {"images": total, "top1_accuracy": counts[0].item() / total,
                f"top{k}_accuracy": counts[1].item() / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("export", help="Package a trained model and fitted NEC head")
    for key in ("run", "output", "classes", "backbone", "head-dir"):
        pack.add_argument("--" + key, type=Path, required=key in {"run", "output"})
    pack.add_argument("--nec", type=int, default=5)
    pack.add_argument("--compact-imagenet", action="store_true",
                      help="Omit the public ResNet-50 V1 and store the ImageNet concept head in FP16")
    predict = commands.add_parser("predict", help="Explain a single image")
    test = commands.add_parser("evaluate", help="Measure accuracy on labeled images")
    for cmd in (predict, test):
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--device", default="cpu")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--maps-dir", type=Path)
    predict.add_argument("--top-k", type=int, default=5)
    test.add_argument("--manifest", type=Path, required=True)
    test.add_argument("--batch-size", type=int, default=16)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "export":
        print(export(**args))
    else:
        model = Predictor(args.pop("checkpoint"), args.pop("device"))
        print(json.dumps(getattr(model, action)(**args), indent=2))


if __name__ == "__main__":
    main()
