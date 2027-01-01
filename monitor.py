"""CLI runner for causal fault detection on simulated detector channels."""

import argparse
from detector.evaluate import FAILURE_EXPLANATIONS, run_benchmark
from detector.simulator import FAULT_TYPES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Z-Score, Isolation Forest, and Rule-Based fault detectors."
    )
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--val-seed", type=int, default=2)
    parser.add_argument("--num-test-seeds", type=int, default=10)
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--samples", type=int, default=6000)
    args = parser.parse_args()

    test_seeds = list(range(args.val_seed + 1, args.val_seed + 1 + args.num_test_seeds))
    res = run_benchmark(
        train_seed=args.train_seed,
        val_seed=args.val_seed,
        test_seeds=test_seeds,
        target_far=args.target_far,
        n=args.samples,
    )

    print("=== Step 1-3: Training & Validation Calibration ===")
    print(
        f"Train seed: {args.train_seed} | Validation seed: {args.val_seed} | "
        f"Target FAR: {args.target_far:.2%} | Samples/run: {args.samples}"
    )
    for name, stats in res["summary"].items():
        val_far = res["validation"][name]["false_alarm_rate"]
        print(
            f"  {name:18s} threshold={stats['threshold']:.4f}  "
            f"val_FAR={val_far:.2%}"
        )

    print(
        f"\n=== Step 4: Multi-Seed Test Results "
        f"(seeds {test_seeds[0]}..{test_seeds[-1]}, mean +/- std) ==="
    )
    for name, stats in res["summary"].items():
        print(
            f"\n{name:18s} "
            f"Precision {stats['precision_mean']:.1%} +/- {stats['precision_std']:.1%} | "
            f"Recall {stats['recall_mean']:.1%} +/- {stats['recall_std']:.1%} | "
            f"FAR {stats['false_alarm_rate_mean']:.2%} +/- {stats['false_alarm_rate_std']:.2%}"
        )
        for fk in FAULT_TYPES:
            fstat = stats["by_fault"][fk]
            delay = (
                f"{fstat['mean_delay_samples']:.1f} samples"
                if fstat["mean_delay_samples"] is not None
                else "n/a (missed)"
            )
            print(
                f"    [{fk:5s}] recall={fstat['sample_recall_mean']:.1%} (+/-{fstat['sample_recall_std']:.1%}), "
                f"event_recall={fstat['event_recall_mean']:.0%}, "
                f"prec_vs_fp={fstat['precision_mean']:.1%}, "
                f"avg_delay={delay}"
            )

    print("\n=== Step 5: Failure Mode Analysis ===")
    for name, notes in FAILURE_EXPLANATIONS.items():
        print(f"\n{name}:")
        for fk in FAULT_TYPES:
            print(f"  - {fk}: {notes[fk]}")


if __name__ == "__main__":
    main()
