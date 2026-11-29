"""Explicit image identities, one saved split, and cached deterministic targets."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
from collections import Counter
from contextlib import closing

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from spatial_cbm.targets import SpatialTargetCache, pad_sparse_targets


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def absolute(path, base):
    path = Path(path).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def image_reference(value, base):
    if isinstance(value, str):
        return absolute(value, base)
    if not isinstance(value, dict) or set(value) != {'archive', 'offset', 'size'}:
        raise ValueError('Image must be a filename or an archive/offset/size record')
    if type(value['offset']) is not int or type(value['size']) is not int or value['offset'] < 0 or value['size'] < 1:
        raise ValueError('Invalid archive byte range')
    return dict(value, archive=absolute(value['archive'], base))


def detections(row, base):
    if 'detections' in row:
        items = row['detections']
    elif 'annotation' in row:
        payload = json.loads(Path(absolute(row['annotation'], base)).read_text())
        expected = row.get('annotation_image_id', row['id'])
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            actual = payload[0].get('file_name', payload[0].get('image_id'))
            items = payload[1:]
        elif isinstance(payload, dict):
            actual, items = payload.get('image_id'), payload.get('detections')
        else:
            raise ValueError('Malformed annotation file')
        if (type(actual) not in (str, int) or (isinstance(actual,str) and not actual.strip())
                or type(actual) is not type(expected) or actual != expected):
            raise ValueError(f'Annotation/image identity mismatch: {actual!r} != {expected!r}')
    else:
        return None  # A backbone-only manifest cannot silently train concept negatives.
    if not isinstance(items, list):
        raise ValueError('Detections must be a list; use [] for a verified negative image')
    result = []
    for item in items:
        label = item.get('concept', item.get('label'))
        confidence = float(item.get('confidence', item.get('logit', float('nan'))))
        box = item.get('box')
        coordinates = item.get('coordinates', row.get('box_coordinates'))
        if not isinstance(label, str) or not label.strip() or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid concept label or confidence')
        if box is not None:
            if coordinates not in {'normalized_xyxy', 'pixel_xyxy'}:
                raise ValueError('Box coordinates must be explicit; coordinate guessing is not supported')
            if len(box) != 4 or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError('Invalid xyxy box')
            if min(box) < 0 or (coordinates == 'normalized_xyxy' and max(box) > 1):
                raise ValueError('Box coordinates out of bounds')
        result.append(dict(concept=label.strip(), confidence=confidence, box=box, coordinates=coordinates))
    return result


def human_targets(row):
    if 'human_parts' not in row:
        raise ValueError('Human supervision requires explicit human_parts, never detector-label fallback')
    if not isinstance(row['human_parts'],list): raise ValueError('human_parts must be a list')
    result = []
    for part in row['human_parts']:
        label = part.get('concept')
        if not isinstance(label,str) or not label.strip(): raise ValueError('Human part needs an exact concept name')
        if 'polygons' in part:
            if 'box' in part or part.get('coordinates') not in {'pixel_xy','normalized_xy'}:
                raise ValueError('Human polygons need explicit coordinates and no ambiguous box')
            polygons = part['polygons']
            if not isinstance(polygons,list) or not polygons: raise ValueError('Empty human polygon target')
            for polygon in polygons:
                if len(polygon)<6 or len(polygon)%2 or not np.isfinite(polygon).all() or min(polygon)<0:
                    raise ValueError('Invalid human polygon')
                if part['coordinates']=='normalized_xy' and max(polygon)>1:
                    raise ValueError('Normalized human polygon exceeds image bounds')
            result.append(dict(concept=label,confidence=1.,box=None,polygons=[list(p) for p in polygons],coordinates=part['coordinates']))
        elif 'box' in part:
            checked = detections(dict(detections=[dict(part,confidence=1.)]),Path('.'))[0]
            x0,y0,x1,y1 = checked['box']
            result.append(dict(concept=label,confidence=1.,box=None,
                polygons=[[x0,y0,x1,y0,x1,y1,x0,y1]],
                coordinates='normalized_xy' if checked['coordinates']=='normalized_xyxy' else 'pixel_xy'))
        else:
            raise ValueError('Human target requires polygons or a part bounding box')
    merged = {}
    for item in result:
        label = item['concept']
        if label in merged:
            if item['coordinates'] != merged[label]['coordinates']:
                raise ValueError('All human instances of a concept must use the same coordinate convention')
            merged[label]['polygons'].extend(item['polygons'])
        else:
            merged[label] = item
    return list(merged.values())


def prepare(source, output, dataset, concepts=None, split=None, fraction=None, seed=6885, heldout_source=None, supervision='gdino', concept_names='exact', cub_root=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)/'prepared'
        result = _prepare(source,staged,dataset,concepts,split,fraction,seed,heldout_source,supervision,concept_names,cub_root)
        staged.rename(output)
    return result


def _prepare(source, output, dataset, concepts, split, fraction, seed, heldout_source, supervision, concept_names, cub_root):
    source, output = Path(source).resolve(), Path(output).resolve()
    fraction = ({'cub':.1,'imagenet':.1,'places365':.05,'partimagenetpp':.05,'rival10':.1}.get(dataset)
                if fraction is None else fraction)
    if dataset not in {'cub', 'imagenet', 'places365', 'partimagenetpp', 'rival10'} or not 0 < fraction < 1:
        raise ValueError('Invalid dataset or validation fraction')
    if supervision not in {'gdino','human'} or (supervision=='human' and dataset!='partimagenetpp'):
        raise ValueError('Human supervision is supported only for PartImageNet++')
    output.mkdir(parents=True, exist_ok=False)
    bank = [] if concepts is None else [s.strip() for s in Path(concepts).read_text().splitlines() if s.strip()]
    if concept_names not in {'exact','vlg'} or (concept_names=='vlg' and supervision!='gdino'):
        raise ValueError('VLG normalization is for detector annotations only')
    if concept_names == 'vlg':
        from .baselines import concept_key
        # First occurrence fixes channel order; never change a previously prepared bank.
        bank = list(dict.fromkeys(concept_key(name) for name in bank))
        if not all(bank):
            raise ValueError('Empty normalized concept name')
    if len(bank) != len(set(bank)):
        raise ValueError('Duplicate concept names')
    vocab = set(bank)
    coverage = {'training_pool': Counter(), 'test': Counter()}
    expected = {}
    if cub_root is not None:
        if dataset != 'cub' or heldout_source is None:
            raise ValueError('--cub-root requires CUB training and test manifests')
        from .manifest import rows
        for cohort, partition in [('training_pool','train'),('test','test')]:
            expected[cohort] = {r['id']:r['class_id'] for r in rows('cub',cub_root,partition=partition)}

    def targets(row, base, cohort):
        if expected and expected[cohort].get(row['id']) != row['class_id']:
            raise ValueError(f'Image or class not in official CUB {cohort}: {row["id"]}')
        if supervision == 'human':
            return human_targets(row)
        items = detections(row, base)
        for item in items or ():
            if concept_names == 'vlg':
                item['concept'] = concept_key(item['concept'])
            coverage[cohort]['matched' if item['concept'] in vocab else 'outside_vocabulary'] += 1
        return items
    groups, identities, image_ids = {}, {}, set()
    class_names, names_by_class = {}, {}
    image_roster = hashlib.sha256()
    annotated = 0
    with closing(sqlite3.connect(output/'samples.sqlite')) as db, db, source.open() as stream:
        db.execute('CREATE TABLE samples (position INTEGER PRIMARY KEY, id TEXT UNIQUE, image TEXT UNIQUE, class_id INTEGER, detections TEXT)')
        for i, line in enumerate(stream):
            row = json.loads(line)
            sample_id, category = row['id'], row['class_id']
            if not isinstance(sample_id, str) or not sample_id or type(category) is not int or category < 0:
                raise ValueError('Each sample needs a nonempty string id and nonnegative integer class_id')
            if 'class_name' in row:
                name = row['class_name']
                if not isinstance(name,str) or not name or class_names.get(name,category) != category:
                    raise ValueError('Inconsistent training class-name mapping')
                if names_by_class.get(category,name) != name:
                    raise ValueError('Different class names share a training class ID')
                class_names[name] = category
                names_by_class[category] = name
            image = json.dumps(image_reference(row['image'], source.parent), sort_keys=True)
            if sample_id in identities or image in image_ids:
                raise ValueError('Duplicate image or sample identity')
            items = targets(row, source.parent, 'training_pool')
            if supervision=='human' and any(item['concept'] not in bank for item in items):
                raise ValueError('Human concept is not in the explicit vocabulary')
            annotated += items is not None
            db.execute('INSERT INTO samples VALUES (?,?,?,?,?)', (i, sample_id, image, category, json.dumps(items)))
            image_roster.update((json.dumps([sample_id,image,category],separators=(',',':'))+'\n').encode())
            identities[sample_id] = i
            image_ids.add(image)
            groups.setdefault(category, []).append(sample_id)
    if not groups or sorted(groups) != list(range(len(groups))):
        raise ValueError('Class ids must be contiguous from zero')
    if split:
        partition = json.loads(Path(split).read_text())
        train, validation = partition['train'], partition['validation']
    else:
        ids = list(identities)
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
        boundary = len(ids) - int(len(ids)*fraction)
        train = [ids[i] for i in order[:boundary]]
        validation = [ids[i] for i in order[boundary:]]
    if (len(train) != len(set(train)) or len(validation) != len(set(validation))
            or set(train) & set(validation) or set(train) | set(validation) != set(identities)):
        raise ValueError('Split must be disjoint and partition the exact training pool')
    if not train or not validation:
        raise ValueError('Training and validation partitions must both be nonempty')
    test_ids, test_images, test_annotated = set(), set(), 0
    if heldout_source is not None:
        heldout_source = Path(heldout_source).resolve()
        with closing(sqlite3.connect(output/'test.sqlite')) as db, db, heldout_source.open() as stream:
            db.execute('CREATE TABLE samples (position INTEGER PRIMARY KEY, id TEXT UNIQUE, image TEXT UNIQUE, class_id INTEGER, detections TEXT)')
            for i, line in enumerate(stream):
                row = json.loads(line)
                sample_id, category = row['id'], row['class_id']
                if not isinstance(sample_id,str) or not sample_id or type(category) is not int or category not in groups:
                    raise ValueError('Invalid held-out image identity or class')
                if class_names and class_names.get(row.get('class_name')) != category:
                    raise ValueError('Held-out class-name mapping differs from training; reuse the training class map')
                image = json.dumps(image_reference(row['image'],heldout_source.parent),sort_keys=True)
                if sample_id in identities or image in image_ids:
                    raise ValueError('Held-out test overlaps the training pool')
                if sample_id in test_ids or image in test_images:
                    raise ValueError('Duplicate held-out image')
                items = targets(row, heldout_source.parent, 'test')
                if supervision=='human' and any(item['concept'] not in bank for item in items):
                    raise ValueError('Human test concept is not in the explicit vocabulary')
                test_annotated += items is not None
                db.execute('INSERT INTO samples VALUES (?,?,?,?,?)',(i,sample_id,image,category,json.dumps(items)))
                test_ids.add(sample_id); test_images.add(image)
        if not test_ids:
            raise ValueError('Held-out test manifest is empty')
    if expected and (identities.keys()!=expected['training_pool'].keys() or test_ids!=expected['test'].keys()):
        raise ValueError('Manifest does not cover the full official CUB partition')
    save_json(output/'split.json', dict(train=train, validation=validation))
    np.savez(output/'indices.npz', train=[identities[x] for x in train], validation=[identities[x] for x in validation])
    (output/'concepts.txt').write_text('\n'.join(bank) + ('\n' if bank else ''))
    files = {n:digest(output/n) for n in ['samples.sqlite','split.json','indices.npz','concepts.txt']}
    if heldout_source is not None:
        files['test.sqlite'] = digest(output/'test.sqlite')
    protocol = dict(version=1, dataset=dataset, supervision=supervision, source_sha256=digest(source), files=files,
                    training_images_sha256=image_roster.hexdigest(),
                    classes=len(groups), images=len(identities), annotated_images=annotated,
                    train=len(train), validation=len(validation), split_seed=seed if not split else None,
                    split_method='explicit_ids' if split else 'vlg_randperm_truncated',
                    validation_fraction=fraction if not split else len(validation)/len(identities),
                    test_images=len(test_ids), test_annotated_images=test_annotated,
                    test_disjoint_verified=heldout_source is not None,
                    test_source_sha256=digest(heldout_source) if heldout_source is not None else None)
    if supervision == 'gdino':
        if concept_names == 'vlg' and not coverage['training_pool']['matched']:
            raise ValueError('No training detections match the normalized vocabulary')
        protocol.update(concept_names=concept_names, detection_counts=coverage)
    save_json(output/'prepared.json', protocol)
    return protocol


def verify(prepared):
    root = Path(prepared)
    protocol = json.loads((root/'prepared.json').read_text())
    for name, expected in protocol['files'].items():
        if digest(root/name) != expected:
            raise ValueError(f'Prepared data changed: {name}')
    return protocol


def occupancy(box, coordinates, size, resize, crop, grid):
    width, height = size
    xy = np.asarray(box, dtype=np.float64).copy()
    if coordinates == 'normalized_xyxy':
        xy *= [width, height, width, height]
    if xy[2] > width or xy[3] > height:
        raise ValueError('Pixel box exceeds image dimensions')
    rw, rh = ((resize, int(resize*height/width)) if width <= height
              else (int(resize*width/height), resize))
    xy *= [rw/width, rh/height, rw/width, rh/height]
    xy -= [round((rw-crop)/2), round((rh-crop)/2)]*2
    xy = np.clip(xy/crop, 0., 1.)
    starts = np.arange(grid)/grid
    xs = np.maximum(0., np.minimum(starts+1/grid, xy[2])-np.maximum(starts, xy[0]))
    ys = np.maximum(0., np.minimum(starts+1/grid, xy[3])-np.maximum(starts, xy[1]))
    return (ys[:,None]*xs[None,:]*grid*grid).clip(0,1).astype(np.float32)


def target_mask(item, size, resize, crop, grid):
    if 'polygons' not in item:
        return occupancy(item['box'],item['coordinates'],size,resize,crop,grid)
    width,height = size
    canvas = Image.new('L',size,0)
    draw = ImageDraw.Draw(canvas)
    for polygon in item['polygons']:
        xy = np.asarray(polygon,dtype=float).reshape(-1,2)
        if item['coordinates']=='normalized_xy': xy *= [width,height]
        if (xy>np.array([width,height])).any(): raise ValueError('Human polygon exceeds image bounds')
        draw.polygon([tuple(p) for p in xy],fill=255)
    canvas = TF.center_crop(TF.resize(canvas,resize,transforms.InterpolationMode.NEAREST),[crop,crop])
    mask = torch.from_numpy((np.asarray(canvas)>0).astype(np.float32))[None,None]
    return torch.nn.functional.adaptive_avg_pool2d(mask,(grid,grid))[0,0].numpy()


class Samples(Dataset):
    def __init__(self, cfg, split, protocol, concepts=True, metrics=False, augment=False, image_augmentation=None):
        if protocol.get('supervision','gdino') != cfg.data.supervision:
            raise ValueError('Configured supervision differs from prepared annotations')
        self.cfg, self.root, self.concepts = cfg, Path(cfg.data.prepared), concepts
        self.augment = augment
        self.database = 'test.sqlite' if split == 'test' else 'samples.sqlite'
        self.indices = (np.arange(protocol['test_images']) if split == 'test'
                        else np.load(self.root/'indices.npz')[split])
        self.bank = (self.root/'concepts.txt').read_text().splitlines()
        self.lookup = {c:i for i,c in enumerate(self.bank)}
        if cfg.model.method=='vlg_cbm':
            from .baselines import concept_lookup
            self.lookup = concept_lookup(self.bank)
        count_key = 'test_images' if split == 'test' else 'images'
        annotation_key = 'test_annotated_images' if split == 'test' else 'annotated_images'
        if concepts and (not self.bank or protocol[annotation_key] != protocol[count_key]):
            raise ValueError('Concept training requires a vocabulary and explicit annotations for every image')
        self.grid = cfg.data.input_size // (8 if cfg.model.stages == 'conv345' or cfg.model.stage_ablation else 16)
        if cfg.model.spatial_grid:
            self.grid = cfg.model.spatial_grid
        self.cache = None if not concepts else SpatialTargetCache(cfg.data.cache, dict(
            version=1, database=protocol['files'][self.database], vocabulary=self.bank,
            resize=cfg.data.resize_size, crop=cfg.data.input_size, grid=self.grid,
            confidence=cfg.data.confidence, supervision=cfg.data.supervision,presence='full_image', union='maximum_occupancy',
            concept_normalization='vlg' if cfg.model.method=='vlg_cbm' else 'literal'))
        self.metric_cache = None if not metrics else SpatialTargetCache(cfg.data.cache, dict(
            version=1, database=protocol['files'][self.database], vocabulary=self.bank,
            resize=cfg.data.resize_size, crop=cfg.data.input_size, grid=cfg.data.input_size,
            confidence=cfg.data.confidence, supervision=cfg.data.supervision,presence='full_image', union='maximum_occupancy',
            concept_normalization='vlg' if cfg.model.method=='vlg_cbm' else 'literal'))
        self.db, self.pid, self.fds = None, None, {}
        interpolation = (transforms.InterpolationMode.BILINEAR if concepts or cfg.training.stage=='concept'
                         else transforms.InterpolationMode.BICUBIC)
        mean, std = (.485,.456,.406), (.229,.224,.225)
        if cfg.model.backbone == 'clip_vit_b16':
            interpolation = transforms.InterpolationMode.BICUBIC
            mean, std = (.48145466,.4578275,.40821073), (.26862954,.26130258,.27577711)
        if image_augmentation is None:
            image_augmentation = not concepts and cfg.training.stage=='backbone'
        image_augmentation = image_augmentation and split=='train'
        spatial = ([transforms.RandomResizedCrop(cfg.data.input_size, interpolation=interpolation), transforms.RandomHorizontalFlip()]
                   if image_augmentation else
                   [transforms.Resize(cfg.data.resize_size, interpolation=interpolation), transforms.CenterCrop(cfg.data.input_size)])
        if image_augmentation and cfg.training.randaugment_ops:
            spatial.append(transforms.RandAugment(num_ops=cfg.training.randaugment_ops,
                                                 magnitude=cfg.training.randaugment_magnitude))
        self.transform = transforms.Compose(spatial + [transforms.ToTensor(),
            transforms.Normalize(mean,std)])
        if image_augmentation and cfg.training.random_erasing:
            self.transform.transforms.append(transforms.RandomErasing(p=cfg.training.random_erasing))

    def __len__(self):
        return len(self.indices)

    def concept_id(self, name):
        if self.cfg.model.method=='vlg_cbm':
            from .baselines import concept_key
            name = concept_key(name)
        return self.lookup.get(name)

    def __getstate__(self):
        return {**self.__dict__, 'db':None, 'pid':None, 'fds':{}}

    def close(self):
        if getattr(self, 'db', None) is not None:
            self.db.close()
            self.db = None
        for fd in getattr(self, 'fds', {}).values():
            os.close(fd)
        self.fds, self.pid = {}, None
        for name in ('cache', 'metric_cache'):
            cache = getattr(self, name, None)
            if cache is not None:
                cache.close()

    def __del__(self):
        try:
            self.close()
        except (OSError, sqlite3.Error):
            pass  # Process teardown may already have closed worker-owned handles.

    def __getitem__(self, index):
        if self.pid != os.getpid():
            self.close()
            self.db = sqlite3.connect(f'file:{self.root / self.database}?mode=ro', uri=True)
            self.pid, self.fds = os.getpid(), {}
        position = int(self.indices[index])
        _, reference, category, annotations = self.db.execute(
            'SELECT id,image,class_id,detections FROM samples WHERE position=?', (position,)).fetchone()
        reference = json.loads(reference)
        if isinstance(reference, str):
            source = reference
        else:
            archive = reference['archive']
            if archive not in self.fds:
                self.fds[archive] = os.open(archive, os.O_RDONLY)
            data = os.pread(self.fds[archive], reference['size'], reference['offset'])
            if len(data) != reference['size']:
                raise ValueError('Short archive read')
            source = io.BytesIO(data)
        with Image.open(source) as image:
            if self.concepts:
                if self.cfg.model.method=='vlg_cbm' and self.augment:
                    from .baselines import vlg_crop
                    cropped,labels = vlg_crop(image.convert('RGB'),json.loads(annotations),self.lookup,
                        self.cfg.data.confidence,self.cfg.training.vlg_crop_probability)
                    return (self.transform(cropped),labels,torch.empty(0,dtype=torch.long),
                            torch.empty((0,self.grid,self.grid)),category)
                targets = self.cache.get(position)
                if targets is None:
                    labels, masks = np.zeros(len(self.bank), dtype=np.float32), {}
                    for item in json.loads(annotations):
                        c = self.concept_id(item['concept'])
                        if c is None or (self.cfg.data.supervision=='gdino' and item['confidence'] <= self.cfg.data.confidence):
                            continue
                        labels[c] = 1.
                        if item['box'] is not None or 'polygons' in item:
                            mask = target_mask(item, image.size,
                                self.cfg.data.resize_size, self.cfg.data.input_size, self.grid)
                            if mask.any():
                                masks[c] = np.maximum(masks.get(c, np.zeros_like(mask)), mask)
                    ids = sorted(masks)
                    targets = (torch.from_numpy(labels), torch.tensor(ids,dtype=torch.long),
                               torch.from_numpy(np.stack([masks[k] for k in ids]) if ids else
                                                np.zeros((0,self.grid,self.grid),dtype=np.float32)))
                    self.cache.put(position, targets)
                tensor = self.transform(image.convert('RGB'))
                if self.metric_cache is not None:
                    evaluation = self.metric_cache.get(position)
                    if evaluation is None:
                        masks = {}
                        for item in json.loads(annotations):
                            c = self.concept_id(item['concept'])
                            if c is None or (self.cfg.data.supervision=='gdino' and item['confidence'] <= self.cfg.data.confidence):
                                continue
                            if item['box'] is None and 'polygons' not in item: continue
                            mask = target_mask(item,image.size,
                                self.cfg.data.resize_size,self.cfg.data.input_size,self.cfg.data.input_size)
                            if mask.any(): masks[c] = np.maximum(masks.get(c,np.zeros_like(mask)),mask)
                        ids = targets[1].tolist()
                        full = np.stack([masks[c] for c in ids]) if ids else np.zeros((0,self.cfg.data.input_size,self.cfg.data.input_size),dtype=np.float32)
                        evaluation = (targets[0],targets[1],torch.from_numpy(full))
                        self.metric_cache.put(position,evaluation)
                    if not torch.equal(evaluation[1],targets[1]):
                        raise ValueError('Metric and loss target identities differ')
                    return tensor, *targets, evaluation[2], category
                return tensor, *targets, category
            return self.transform(image.convert('RGB')), category


def collate(samples):
    if len(samples[0]) == 6:
        images,labels,indices,masks,metric_masks,classes = zip(*samples)
        _,full,full_valid = pad_sparse_targets(indices,metric_masks,
            mask_h=metric_masks[0].shape[-2],mask_w=metric_masks[0].shape[-1])
        batch = collate([(a,b,c,d,e) for a,b,c,d,e in zip(images,labels,indices,masks,classes)])
        if not torch.equal(full_valid,batch[4]): raise ValueError('Metric target padding mismatch')
        return (*batch[:-1],full,batch[-1])
    images, labels, indices, masks, classes = zip(*samples)
    h, w = masks[0].shape[-2:]
    indices, masks, valid = pad_sparse_targets(indices, masks, mask_h=h, mask_w=w)
    return torch.stack(images), torch.stack(labels), indices, masks, valid, torch.tensor(classes)
