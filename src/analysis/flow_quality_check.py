"""Go/No-Go 1: Evaluate object flow extraction quality.

Metrics:
1. SAM2 mask success rate: episodes with >= 1 detected object
2. Keypoint 8-step survival rate: visibility after 8 steps
3. Flow endpoint in mask rate: tracked point still inside object mask
4. Mask IoU stability: consecutive frame mask overlap

Thresholds (LIBERO):
- Mask success >= 70%
- Survival rate >= 70%
- Endpoint in mask >= 60%
- Mask IoU stability >= 80%
"""
import argparse
import glob
import json
import os

import numpy as np


THRESHOLDS_LIBERO = {
    'mask_success_rate': 0.70,
    'keypoint_survival_rate': 0.70,
    'endpoint_in_mask_rate': 0.60,
    'mask_iou_stability': 0.80,
}

THRESHOLDS_SSV2 = {
    'mask_success_rate': 0.50,
    'keypoint_survival_rate': 0.50,
    'endpoint_in_mask_rate': 0.40,
    # mask_iou_stability not evaluated for SSv2
}

THRESHOLDS = THRESHOLDS_LIBERO  # default


def check_quality(flow_dir: str, dataset: str = 'libero'):
    """Compute and report quality metrics from extraction summary.

    Args:
        flow_dir: directory containing extraction_summary.json
        dataset: 'libero' or 'ssv2' (different thresholds)
    """
    global THRESHOLDS
    if dataset == 'ssv2':
        THRESHOLDS = THRESHOLDS_SSV2
    else:
        THRESHOLDS = THRESHOLDS_LIBERO

    summary_path = os.path.join(flow_dir, 'extraction_summary.json')
    if not os.path.exists(summary_path):
        print(f"ERROR: {summary_path} not found. Run extract_object_flow.py first.")
        return

    with open(summary_path) as f:
        all_metrics = json.load(f)

    total = len(all_metrics)
    successful = [m for m in all_metrics if m.get('success')]
    failed = [m for m in all_metrics if not m.get('success')]

    # Metric 1: Mask success rate
    mask_success_rate = len(successful) / max(total, 1)

    if not successful:
        print("FATAL: No episodes succeeded. Cannot compute metrics.")
        print("Go/No-Go 1: NO-GO")
        return

    # Metrics 2-4: Averages over successful episodes
    survival_rates = [m['keypoint_survival_rate'] for m in successful]
    endpoint_rates = [m['endpoint_in_mask_rate'] for m in successful]
    iou_stabilities = [m['mask_iou_stability'] for m in successful]

    results = {
        'mask_success_rate': mask_success_rate,
        'keypoint_survival_rate': np.mean(survival_rates),
        'endpoint_in_mask_rate': np.mean(endpoint_rates),
    }
    if 'mask_iou_stability' in THRESHOLDS:
        results['mask_iou_stability'] = np.mean(iou_stabilities)

    # Print report
    print("=" * 60)
    print("  Go/No-Go 1: Object Flow Quality Report")
    print("=" * 60)
    print(f"\nTotal episodes: {total}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    if failed:
        reasons = {}
        for m in failed:
            r = m.get('reason', 'unknown')
            reasons[r] = reasons.get(r, 0) + 1
        print(f"Failure reasons: {reasons}")

    print(f"\n{'Metric':<30} {'Value':>8} {'Threshold':>10} {'Pass?':>6}")
    print("-" * 60)

    all_pass = True
    for metric, value in results.items():
        threshold = THRESHOLDS[metric]
        passed = value >= threshold
        if not passed:
            all_pass = False
        status = "PASS" if passed else "FAIL"
        print(f"{metric:<30} {value:>8.3f} {threshold:>10.2f} {status:>6}")

    print("-" * 60)

    # Per-metric distributions
    print(f"\nDistributions (successful episodes):")
    for name, values in [
        ('keypoint_survival_rate', survival_rates),
        ('endpoint_in_mask_rate', endpoint_rates),
        ('mask_iou_stability', iou_stabilities),
    ]:
        arr = np.array(values)
        print(f"  {name}: mean={arr.mean():.3f} std={arr.std():.3f} "
              f"min={arr.min():.3f} max={arr.max():.3f} "
              f"median={np.median(arr):.3f}")

    # Object count distribution
    n_objs = [m['n_objects'] for m in successful]
    print(f"\n  n_objects: mean={np.mean(n_objs):.1f} "
          f"min={min(n_objs)} max={max(n_objs)} "
          f"distribution={dict(zip(*np.unique(n_objs, return_counts=True)))}")

    print(f"\n{'=' * 60}")
    if all_pass:
        print("  DECISION: GO - All metrics meet thresholds")
        print("  Proceed to SSv2 validation and flow head training")
    else:
        print("  DECISION: NO-GO - Some metrics below threshold")
        print("  Action: Review failed metrics and adjust pipeline parameters")
    print(f"{'=' * 60}")

    # Save report
    report = {
        'total_episodes': total,
        'successful': len(successful),
        'failed': len(failed),
        'metrics': results,
        'thresholds': THRESHOLDS,
        'decision': 'GO' if all_pass else 'NO-GO',
    }
    report_path = os.path.join(flow_dir, 'quality_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Go/No-Go 1: Flow quality check")
    parser.add_argument('--flow_dir', type=str, required=True,
                        help='Directory with flow .npz files and extraction_summary.json')
    parser.add_argument('--dataset', type=str, default='libero',
                        choices=['libero', 'ssv2'],
                        help='Dataset type (different thresholds)')
    args = parser.parse_args()

    check_quality(args.flow_dir, dataset=args.dataset)


if __name__ == '__main__':
    main()
