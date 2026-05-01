import cv2 as cv
import numpy as np
import os
import sys
from glob import glob

def compute_seg_f1(binary_path, gt_path, resize):
    binary = cv.imread(binary_path, cv.IMREAD_GRAYSCALE)
    gt = cv.imread(gt_path, cv.IMREAD_GRAYSCALE)
    gt = cv.resize(gt, (resize, resize))
    pred = (binary > 127).astype(int).flatten()
    gt = (gt > 127).astype(int).flatten()
    tp = (pred * gt).sum()
    fp = (pred * (1 - gt)).sum()
    fn = ((1 - pred) * gt).sum()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <saved_results_dir> <data_dir> [--resize 320]")
        print(f"  e.g. python {sys.argv[0]} ./saved_results ./data/mvtec")
        sys.exit(1)

    results_dir = sys.argv[1]
    data_dir = sys.argv[2]
    resize = 320
    if '--resize' in sys.argv:
        resize = int(sys.argv[sys.argv.index('--resize') + 1])

    heatmaps_dir = os.path.join(results_dir, 'heatmaps')
    categories = sorted(os.listdir(heatmaps_dir))

    all_f1s = []

    for category in categories:
        cat_dir = os.path.join(heatmaps_dir, category)
        anomaly_types = [d for d in sorted(os.listdir(cat_dir)) if d != 'good']

        cat_tp, cat_fp, cat_fn = 0, 0, 0
        cat_results = []

        for anomaly_type in anomaly_types:
            binary_files = sorted(glob(os.path.join(cat_dir, anomaly_type, '*_binary.png')))

            for binary_path in binary_files:
                image_name = os.path.basename(binary_path).replace('_binary.png', '')
                gt_path = os.path.join(data_dir, category, 'ground_truth', anomaly_type, f'{image_name}_mask.png')

                if not os.path.exists(gt_path):
                    print(f"  Warning: GT not found for {category}/{anomaly_type}/{image_name}")
                    continue

                p, r, f1 = compute_seg_f1(binary_path, gt_path, resize)
                cat_results.append((anomaly_type, image_name, p, r, f1))

                binary = cv.imread(binary_path, cv.IMREAD_GRAYSCALE)
                gt = cv.resize(cv.imread(gt_path, cv.IMREAD_GRAYSCALE), (resize, resize))
                pred = (binary > 127).astype(int).flatten()
                gt_flat = (gt > 127).astype(int).flatten()
                cat_tp += (pred * gt_flat).sum()
                cat_fp += (pred * (1 - gt_flat)).sum()
                cat_fn += ((1 - pred) * gt_flat).sum()

        cat_precision = cat_tp / (cat_tp + cat_fp + 1e-8)
        cat_recall = cat_tp / (cat_tp + cat_fn + 1e-8)
        cat_f1 = 2 * cat_precision * cat_recall / (cat_precision + cat_recall + 1e-8)
        all_f1s.append(cat_f1)

        print(f"  {category:<15} SegF1={cat_f1:.4f}")

    print(f"\n  {'Average':<15} SegF1={np.mean(all_f1s):.4f}  ({len(all_f1s)} categories)")


if __name__ == '__main__':
    main()
