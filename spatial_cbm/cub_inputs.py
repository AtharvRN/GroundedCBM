"""Prepare the public CUB backbone and upstream VLG-CBM ImageFolder annotations."""
import argparse
import hashlib
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from .training.data import detections, digest
from .training.manifest import rows


LEGACY_ORDER = {
    'train': '4dd7a4a0d0348163482267d5d352491f49b63662509a87bda5d72f81450912b2',
    'test': '45e24313e5aaed89d93363e485df4cca01d4b9d77ba947bbe4b8ce1a0fcdf90f',
}
LEGACY_CONTENTS = {
    'train': '2d4843444ba55c045e21763a2cbe29377abc2a1ecaf723297f627ed6b8cedd51',
    'test': 'a4b757601285c7a56c5056746a262d8e6d74437a6550d56ab4456c81c794f3d5',
}
WEIGHT_NAME = 'resnet18_cub-2333-200d8b9c.pth'
WEIGHT_SHA256 = '3f17083f874124060f882a2d375efc7ebdcb7d9144a56dd2d6a368f2c8b84551'


def convert_backbone(archive, output):
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read(WEIGHT_NAME)
    if hashlib.sha256(raw).hexdigest() != WEIGHT_SHA256:
        raise ValueError('Unexpected CUB backbone; expected the original pytorchcv release')
    weights = {}
    for key, tensor in torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True).items():
        key = key.replace('features.init_block.conv.conv.', 'conv1.').replace('features.init_block.conv.bn.', 'bn1.')
        key = re.sub(r'^features\.stage(\d+)\.unit(\d+)\.', lambda m: f'layer{m[1]}.{int(m[2])-1}.', key)
        key = re.sub(r'body\.conv(\d+)\.(conv|bn)\.', lambda m: f'{m[2]}{m[1]}.', key)
        key = key.replace('identity_conv.conv.', 'downsample.0.').replace('identity_conv.bn.', 'downsample.1.')
        weights[key.replace('output.', 'fc.')] = tensor
    resnet18(num_classes=200).load_state_dict(weights, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)/'backbone.pt'
        torch.save(weights, staged)
        os.link(staged, output)


def legacy_order(roster, partition):
    asset = Path(__file__).resolve().parents[1]/'concepts/cub_grayscale_detections.jsonl'
    extra = {}
    for line in asset.read_text().splitlines():
        entry = json.loads(line)
        if entry['split'] != partition:
            continue
        key = entry['id']
        if key not in roster or key in extra or digest(roster[key]['image']) != entry['sha256']:
            raise ValueError(f'Grayscale image identity mismatch: {key}')
        extra[key] = entry['detections']
    # Upstream ImageFolder sorted class then basename, excluding non-RGB images.
    names = sorted(roster.keys() - extra.keys())
    if hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest() != LEGACY_ORDER[partition]:
        raise ValueError('Legacy CUB split differs from the official generator roster')
    return {name:i for i,name in enumerate(names)}, extra


def convert_split(root, partition, imagefolder, annotations, output):
    official = list(rows('cub', root, partition=partition))
    roster = {r['id']: r for r in official}
    if len(roster) != len(official) or not roster:
        raise ValueError('Invalid official CUB partition')
    if imagefolder is None:
        if annotations.name != {'train':'cub_train','test':'cub_val'}[partition]:
            raise ValueError('Expected cub_train or cub_val from the upstream annotation archive')
        indices, extra = legacy_order(roster, partition)
    else:
        indices, extra = {}, {}
        for i, (name, label) in enumerate(ImageFolder(imagefolder).samples):
            p = Path(name)
            key = p.relative_to(imagefolder).as_posix()
            if key not in roster or key in indices or label != roster[key]['class_id']:
                raise ValueError(f'Generator image/class is not in the official partition: {key}')
            original = Path(roster[key]['image'])
            if not p.samefile(original) and digest(p) != digest(original):
                raise ValueError(f'Generator image bytes differ: {key}')
            indices[key] = i
        if set(indices) != roster.keys():
            raise ValueError('Custom ImageFolder must cover the entire official partition')
    files = {p.name for p in annotations.glob('*.json')}
    if files != {f'{i}.json' for i in range(len(indices))}:
        raise ValueError('Numbered JSONs do not cover this exact generator ImageFolder')
    output.parent.mkdir(parents=True, exist_ok=True)
    clipped = discarded = 0
    hashes = [b''] * len(indices) if imagefolder is None else None
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)/'rows.jsonl'
        with staged.open('w') as stream:
            for row in official:
                key = row['id']
                if key in extra:
                    raw = extra[key]
                else:
                    index = indices[key]
                    contents = (annotations/f'{index}.json').read_bytes()
                    if hashes is not None:
                        hashes[index] = hashlib.sha256(contents).digest()
                    payload = json.loads(contents)
                    if not isinstance(payload, list) or not payload or payload[0] != {'img_path': None}:
                        raise ValueError(f'Expected upstream CUB annotation header for {key}')
                    raw = payload[1:]
                with Image.open(row['image']) as im:
                    width, height = im.size
                items = []
                for item in raw:
                    box = item['box']
                    if len(box) != 4 or not all(map(math.isfinite,box)) or box[0]>box[2] or box[1]>box[3]:
                        raise ValueError(f'Malformed detector box for {key}')
                    bounded = [min(max(v,0),limit) for v,limit in zip(box,(width,height,width,height))]
                    clipped += bounded != box
                    if bounded[0] == bounded[2] or bounded[1] == bounded[3]:
                        discarded += 1
                        continue
                    items.append(dict(label=item['label'],logit=item['logit'],box=bounded))
                items = detections(dict(detections=items,box_coordinates='pixel_xyxy'),annotations)
                stream.write(json.dumps(dict(row,detections=items))+'\n')
        if hashes is not None and hashlib.sha256(b''.join(hashes)).hexdigest() != LEGACY_CONTENTS[partition]:
            raise ValueError('Numbered annotation contents differ from the original VLG-CBM archive')
        os.link(staged, output)
    return dict(images=len(official), numbered=len(indices), supplemental=len(extra),
                clipped_boxes=clipped, degenerate_boxes=discarded, manifest_sha256=digest(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    backbone = commands.add_parser('backbone')
    backbone.add_argument('--archive', type=Path, required=True)
    backbone.add_argument('--output', type=Path, required=True)
    manifest = commands.add_parser('manifest')
    for arg in ('root','annotations','output'):
        manifest.add_argument('--'+arg, type=Path, required=True)
    manifest.add_argument('--partition', choices=['train','test'], required=True)
    manifest.add_argument('--imagefolder', type=Path, help='Exact generator ImageFolder for custom full-split outputs; default: original VLG CUB archive')
    args = parser.parse_args()
    if args.command == 'backbone':
        convert_backbone(args.archive,args.output)
        print(f'Converted {WEIGHT_NAME} to {args.output}')
    else:
        print(json.dumps(convert_split(args.root,args.partition,args.imagefolder,args.annotations,args.output)))


if __name__ == '__main__':
    main()
