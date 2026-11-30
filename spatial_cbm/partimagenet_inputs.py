"""Prepare PartImageNet++ class-conditional Grounding DINO box supervision."""
import argparse
import json
from contextlib import ExitStack
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torchvision.ops import box_convert

from .training.data import digest, save_json


def normalized(name):
    return ' '.join(name.replace('_', ' ').lower().split())


def part_name(name, obj):
    name = normalized(name)
    prefix = obj + ' '
    return name[len(prefix):] if name.startswith(prefix) else name.split()[-1]


def internal_split(pool):
    # Use the seeded permutation for membership, and keep the manifest order for loading.
    n = max(1, len(pool) // 20)
    if n >= len(pool):
        raise ValueError('Too few images to create an internal validation split')
    perm = torch.randperm(len(pool), generator=torch.Generator().manual_seed(42))
    validation = set(perm[:n].tolist())
    return dict(train=[name for i, name in enumerate(pool) if i not in validation],
                validation=[name for i, name in enumerate(pool) if i in validation])


def manifest(parts, images, output):
    """Preserve COCO image order within each class; never read per-image mask labels."""
    classes = {Path(r['file name']).stem: normalized(r['object name'])
               for r in json.loads((parts / 'category_name.json').read_text())}
    files = sorted((parts / 'json').glob('*.json'))
    if not files or {f.stem for f in files} != classes.keys():
        raise ValueError('Expected one json/<WNID>.json per class in category_name.json')
    if output.exists():
        raise FileExistsError(output)
    images = images.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / 'manifest'
        staged.mkdir()
        pool, seen, bank = [], set(), set()
        with ExitStack() as stack:
            streams = [stack.enter_context((staged / name).open('w'))
                       for name in ('train.jsonl', 'test.jsonl')]
            for class_id, path in enumerate(files):
                wnid = path.stem
                data = json.loads(path.read_text())
                labels = sorted({part_name(c['name'], classes[wnid]) for c in data['categories']})
                rows = data['images']
                if not labels or len(rows) < 2:
                    raise ValueError(f'{wnid}: expected part categories and at least two images')
                bank.update(labels)
                cutoff = len(rows) - max(1, round(0.1 * len(rows)))
                for index, row in enumerate(rows):
                    rel = Path(row['file_name'])
                    if len(rel.parts) != 2 or rel.parent.name != wnid or str(rel) in seen:
                        raise ValueError(f'Invalid or duplicate image ID: {rel}')
                    image = images / rel
                    if not image.is_file():
                        raise FileNotFoundError(image)
                    name = str(rel)
                    seen.add(name)
                    if index < cutoff:
                        pool.append(name)
                    record = dict(id=name, image=str(image), class_id=class_id, class_name=wnid,
                                  labels=labels, annotation=f'boxes/{name}.json',
                                  box_coordinates='pixel_xyxy')
                    streams[int(index >= cutoff)].write(json.dumps(record) + '\n')
        save_json(staged / 'split.json', internal_split(pool))
        (staged / 'concepts.txt').write_text(''.join(label + '\n' for label in sorted(bank)))
        staged.rename(output)
    print(f'{len(pool)} training-pool images, {len(seen)-len(pool)} test images, {len(bank)} parts')


def decode(logits, boxes, positive, labels, size, threshold):
    """Mean token probability per phrase/query; keep every passing box in original pixels."""
    scores = positive @ logits.sigmoid().T
    if (not torch.isfinite(scores).all() or not torch.isfinite(boxes).all()
            or not (positive.sum(1) > 0).all()):
        raise ValueError('Invalid detector outputs or unmapped prompt')
    width, height = size
    corners = box_convert(boxes, 'cxcywh', 'xyxy').clamp(0, 1)
    corners = corners * corners.new_tensor([width, height, width, height])
    keep = (scores > threshold) & (corners[:, 2:] > corners[:, :2]).all(1)
    parts, queries = keep.nonzero(as_tuple=True)
    return [dict(concept=labels[p], confidence=round(conf, 4), box=box)
            for p, conf, box in zip(parts.tolist(), scores[parts, queries].tolist(), corners[queries].tolist())]


def load_detector(config, weights, device, threshold):
    import groundingdino.datasets.transforms as T
    from groundingdino.models import build_model
    from groundingdino.util.misc import nested_tensor_from_tensor_list
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict
    from groundingdino.util.vl_utils import create_positive_map_from_span
    from evals.gdino_presence import prompt_chunks

    cfg = SLConfig.fromfile(str(config))
    cfg.device = device
    model = build_model(cfg)
    state = torch.load(weights, map_location='cpu', weights_only=False)['model']
    missing = model.load_state_dict(clean_state_dict(state), strict=False).missing_keys
    if missing:
        raise ValueError(f'Detector config and weights do not match: {missing}')
    model.to(device).eval()
    transform = T.Compose([T.RandomResize([800], max_size=1333), T.ToTensor(),
                           T.Normalize([.485, .456, .406], [.229, .224, .225])])

    @torch.inference_mode()
    def detect(batch):
        labels = batch[0]['labels']
        inputs, sizes = [], []
        for row in batch:
            with Image.open(row['image']) as image:
                sizes.append(image.size)
                tensor, _ = transform(image.convert('RGB'), None)
                inputs.append(tensor.to(device))
        results = [[] for _ in batch]
        samples = nested_tensor_from_tensor_list(inputs).to(device)
        for chunk in prompt_chunks(labels, model.tokenizer, min(240, model.max_text_len), 48):
            caption = chunk['caption']
            positive = create_positive_map_from_span(model.tokenizer(caption), token_span=chunk['spans']).to(device)
            out = model(samples, captions=[caption] * len(batch))
            for i, size in enumerate(sizes):
                results[i].extend(decode(out['pred_logits'][i], out['pred_boxes'][i], positive,
                                         labels[chunk['start']:chunk['end']], size, threshold))
        return results

    return detect


def annotate(root, detector, batch_size):
    for split in ('train', 'test'):
        done = skipped = 0
        with (root / f'{split}.jsonl').open() as stream:
            def pending():
                nonlocal skipped
                for line in stream:
                    row = json.loads(line)
                    if (root / row['annotation']).is_file():
                        skipped += 1
                    else:
                        yield row
            for _, group in groupby(pending(), key=lambda r: r['labels']):
                while batch := list(islice(group, batch_size)):
                    results = detector(batch)
                    if len(results) != len(batch):
                        raise ValueError('Detector returned the wrong number of images')
                    for row, boxes in zip(batch, results):
                        dest = root / row['annotation']
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        save_json(dest, dict(image_id=row['id'], detections=boxes))
                        done += 1
                    if done // 500 != (done-len(batch)) // 500:
                        print(f'{split}: wrote {done} annotations', flush=True)
        print(f'{split}: wrote {done}, reused {skipped}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    build = sub.add_parser('manifest')
    for key in ('parts', 'images', 'output'):
        build.add_argument('--' + key, type=Path, required=True)
    run = sub.add_parser('annotate')
    for key in ('manifest-dir', 'config', 'weights'):
        run.add_argument('--' + key, type=Path, required=True)
    run.add_argument('--device', default='cuda')
    run.add_argument('--threshold', type=float, default=.15)
    run.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.action == 'manifest':
        return manifest(args.parts, args.images, args.output)
    if args.batch_size < 1 or not 0 <= args.threshold <= 1:
        parser.error('Expected a positive batch size and a threshold in [0, 1]')
    root = args.manifest_dir
    settings = dict(config=digest(args.config), weights=digest(args.weights), threshold=args.threshold,
                    batch_size=args.batch_size, device=args.device, annotator=digest(__file__),
                    manifests=[digest(root / f'{s}.jsonl') for s in ('train', 'test')])
    pin = root / 'detector.json'
    if pin.exists():
        if json.loads(pin.read_text()) != settings:
            parser.error('Detector settings or input manifests changed; use a fresh manifest directory')
    elif (root / 'boxes').exists():
        parser.error('Found annotations without detector settings; use a fresh manifest directory')
    detector = load_detector(args.config, args.weights, args.device, args.threshold)
    save_json(pin, settings)
    annotate(root, detector, args.batch_size)


if __name__ == '__main__':
    main()
