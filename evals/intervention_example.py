"""Apply spatial corrections to a standalone SpG-CBM checkpoint with LSE pooling."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from evals.intervention import native_masks, pool
from spatial_cbm.inference import Predictor


@torch.inference_mode()
def run(checkpoint, image, concept, mask, output, device="cpu"):
    model = Predictor(checkpoint, device)
    if model.head.residual_spatial_pooling != "lse" or model.head.fusion not in {"residual", "convex"}:
        raise ValueError("Use a residual or convex SpG-CBM checkpoint with LSE pooling.")
    spatial_weight = (1 - float(model.head.mixing_alpha()) if model.head.fusion == "convex"
                      else model.head.residual_alpha)
    if len(concept) != len(mask) or len(set(concept)) != len(concept):
        raise ValueError("Provide one mask per concept, in order, with no duplicate concepts.")
    with Image.open(image) as im:
        crop = model.crop(im.convert("RGB"))
    out = model.head(model.encoder(model.image(image)[None].to(device)))
    before = out["final_logits"]
    after = before.clone()
    edits = []
    for name, path in zip(concept, mask):
        index = model.concepts.index(name)
        with Image.open(path) as im:
            pixels = np.asarray(im.convert("L"))
        if pixels.shape != (crop.height, crop.width) or not np.isin(pixels, [0, 1, 255]).all() or not pixels.any():
            raise ValueError("Supply a nonempty binary mask aligned to the model's center crop.")
        native = out["spatial_maps"][0, index].cpu().numpy()
        occupancy, _ = native_masks(pixels > 0, native.shape[-1])
        q = np.clip(occupancy.astype(float), .001, .999)
        replacement = np.log(q / (1 - q))
        s0, s1 = pool(np.stack([native, replacement]), "lse")
        after[0, index] += float(spatial_weight * (s1 - s0))
        folder = output / f"concept-{index}"
        folder.mkdir(parents=True, exist_ok=True)
        for key, values in (("before", torch.as_tensor(native).sigmoid().numpy()),
                            ("after", q), ("feedback", pixels > 0)):
            opacity = Image.fromarray((values * 160).astype("uint8")).resize(
                crop.size, Image.Resampling.BILINEAR)
            Image.composite(Image.new("RGB", crop.size, "#ff4300"), crop, opacity).save(folder / f"{key}.png")
        edits.append(dict(concept=name, concept_id=index, overlays=folder.name,
                          pooled_before=float(s0), pooled_after=float(s1),
                          fused_before=float(before[0, index]), fused_after=float(after[0, index])))
    probs = F.linear((torch.cat([before, after]) - model.mean) / model.std,
                     model.weight, model.bias).softmax(dim=1)
    winners = probs.argmax(dim=1).tolist()
    result = {"edits": edits, "rule": "replace", "prediction_changed": winners[0] != winners[1]}
    for i, key in enumerate(("before", "after")):
        result[key] = dict(predicted_class=model.classes[winners[i]], class_id=winners[i],
                           probability=float(probs[i, winners[i]]),
                           class_probabilities={model.classes[j]: float(probs[i,j]) for j in dict.fromkeys(winners)})
    report = json.dumps(result, indent=2)
    (output / "intervention.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "image", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--concept", action="append", required=True)
    p.add_argument("--mask", type=Path, action="append", required=True)
    p.add_argument("--device", default="cpu")
    run(**vars(p.parse_args()))
