"""Evaluate one 17-landmark primate per image on the METR test split."""
import argparse
import json
import math
from pathlib import Path


def load(path):
    with path.open() as stream:
        return json.load(stream)


def pck(ground_truth, predictions, normalization):
    category, = ground_truth['categories']
    names = category['keypoints']
    hits = [0] * len(names)
    annotations = ground_truth['annotations']
    expected = {ann['image_id'] for ann in annotations}
    by_image = {p['image_id']: p for p in predictions}
    if len(expected) != len(annotations) or expected != by_image.keys() or len(by_image) != len(predictions):
        raise ValueError('Expected exactly one annotation and prediction per test image')
    for ann in annotations:
        reference = ann['keypoints']
        estimate = by_image[ann['image_id']]['keypoints']
        if len(estimate) != len(reference) or len(reference) != len(names) * 3:
            raise ValueError(f"Invalid keypoint count for image {ann['image_id']}")
        scale = math.sqrt(ann['area']) if normalization == 'sqrt-area' else ann['bbox'][2]
        for i in range(len(names)):
            x, y = 3 * i, 3 * i + 1
            distance = math.hypot(reference[x] - estimate[x], reference[y] - estimate[y])
            hits[i] += distance < 0.2 * scale
    return {name: h / len(annotations) for name, h in zip(names, hits)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--normalization', choices=['sqrt-area', 'bbox-width'], default='sqrt-area')
    parser.add_argument('--ap', action='store_true', help='Also run COCO keypoint AP')
    args = parser.parse_args()
    scores = pck(load(args.annotations), load(args.predictions), args.normalization)
    for key, value in scores.items():
        print(f'{key:16} {value:.3f}')
    print(f'Mean PCK@0.2     {sum(scores.values()) / len(scores):.4f}')
    if args.ap:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        gt = COCO(str(args.annotations))
        evaluator = COCOeval(gt, gt.loadRes(str(args.predictions)), 'keypoints')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
