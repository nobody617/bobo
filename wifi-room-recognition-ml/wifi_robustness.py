"""Extend the Wi-Fi fingerprint experiment to signed shifts and channel noise."""

import argparse
import random
import statistics
from collections import defaultdict
from heapq import nsmallest
from pathlib import Path

from wifi_experiment import (
    FEATURE_COUNT,
    LABELS,
    SEEDS,
    centered_fingerprint,
    confusion_matrix,
    five_neighbors,
    macro_f1_percent,
    read_fingerprints,
    stratified_split,
    vote,
    write_csv,
)


SIGNED_OFFSETS = (-9, -6, -3, 0, 3, 6, 9)
WEIGHT_OFFSETS = (-9, 0, 9)
NOISE_OFFSETS = (0, 6)
NOISE_LEVELS = (2, 4, 6)
WEIGHT_DENOMINATOR = 16
INTERMEDIATE_WEIGHTS = {"lambda_1_16": 1, "lambda_1_4": 4, "lambda_1_2": 8}
RAW = "raw_5nn"
CENTERED = "centered_5nn"
MEAN_ONLY = "mean_only_5nn"


def integer_rank_inputs(query, training_parts):
    """Reuse the orthogonal distance components for all pure shifts."""
    query_sum = sum(query)
    query_shape = centered_fingerprint(query)
    return [
        (
            sum((left - right) ** 2 for left, right in zip(query_shape, shape)),
            query_sum - total, index, room,
        )
        for index, shape, total, room in training_parts
    ]


def weighted_prediction(components, offset, numerator):
    # 16 * 49 * D: exact integer ranking for all tested rational weights.
    shift = FEATURE_COUNT * offset
    common_scale = FEATURE_COUNT * numerator
    ranked = (
        (WEIGHT_DENOMINATOR * shape_sq + common_scale * (delta_sum + shift) ** 2, row, label)
        for shape_sq, delta_sum, row, label in components
    )
    return vote(nsmallest(5, ranked))


def pure_shift_predictions(test, training):
    training_parts = [
        (row, centered_fingerprint(features), sum(features), room)
        for row, features, room in training
    ]
    predictions = defaultdict(list)
    centered_predictions = []
    for query, _ in test:
        components = integer_rank_inputs(query, training_parts)
        centered_predictions.append(weighted_prediction(components, 0, 0))
        mean_ranking = ((abs(delta_sum), row, room) for _, delta_sum, row, room in components)
        predictions[0, 0, MEAN_ONLY].append(vote(nsmallest(5, mean_ranking)))
        for offset in SIGNED_OFFSETS:
            prediction = weighted_prediction(components, offset, WEIGHT_DENOMINATOR)
            predictions[offset, 0, RAW].append(prediction)
        for offset in WEIGHT_OFFSETS:
            for model, numerator in INTERMEDIATE_WEIGHTS.items():
                prediction = weighted_prediction(components, offset, numerator)
                predictions[offset, 0, model].append(prediction)
    for offset in SIGNED_OFFSETS:
        predictions[offset, 0, CENTERED] = centered_predictions
    return predictions


def noise_predictions(test, training, seed):
    centered_training = [
        (row, centered_fingerprint(features), room) for row, features, room in training
    ]
    generator = random.Random(10000 + seed)
    predictions = defaultdict(list)
    for features, _ in test:
        standard_noise = tuple(generator.gauss(0, 1) for _ in features)
        for sigma in NOISE_LEVELS:
            noisy = tuple(value + sigma * noise for value, noise in zip(features, standard_noise))
            # Remove the mean of the perturbed scan. The centered representation
            # is shared across offsets by the exact algebraic invariance.
            centered_query = centered_fingerprint(noisy)
            centered_predicted = vote(five_neighbors(centered_query, centered_training))
            for offset in NOISE_OFFSETS:
                query = tuple(value + offset for value in noisy)
                predictions[offset, sigma, RAW].append(vote(five_neighbors(query, training)))
                predictions[offset, sigma, CENTERED].append(centered_predicted)
    return predictions


def signal_rows(samples):
    for room in LABELS:
        features = [values for values, label in samples if label == room]
        means = [sum(values) / FEATURE_COUNT for values in features]
        column_means = [statistics.mean(column) for column in zip(*features)]
        overall = statistics.mean(means)
        yield (
            room, len(features), f"{overall:.8f}", f"{statistics.stdev(means):.8f}",
            *(f"{value:.8f}" for value in column_means),
            *(f"{value - overall:.8f}" for value in column_means),
        )


def run_extension(samples, output):
    by_case = defaultdict(list)
    recalls_by_case = defaultdict(list)
    run_rows = []
    for seed in SEEDS:
        training_ids, test_ids = stratified_split(samples, seed)
        training = [(index, *samples[index]) for index in training_ids]
        test = [samples[index] for index in test_ids]
        labels = [label for _, label in test]
        predictions = pure_shift_predictions(test, training)
        predictions.update(noise_predictions(test, training, seed))
        for case, predicted in sorted(predictions.items()):
            offset, sigma, model = case
            matrix = confusion_matrix(labels, predicted)
            correct = sum(matrix[index][index] for index in range(len(LABELS)))
            accuracy = 100 * correct / len(test)
            macro_f1 = macro_f1_percent(matrix)
            run_rows.append((seed, *case, correct, len(test), f"{accuracy:.8f}", f"{macro_f1:.8f}"))
            by_case[case].append((accuracy, macro_f1))
            if sigma == 0 and offset in WEIGHT_OFFSETS and model in (RAW, CENTERED):
                for index, row in enumerate(matrix):
                    recalls_by_case[offset, model, LABELS[index]].append(100 * row[index] / sum(row))
        print(f"Finished split with seed {seed}.", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "extended_metrics_by_run.csv",
              ("seed", "offset_db", "noise_sigma_db", "model", "correct", "test_n", "accuracy_pct", "macro_f1_pct"),
              run_rows)
    summary_rows = []
    for case, runs in sorted(by_case.items()):
        accuracy, f1 = zip(*runs)
        summary_rows.append((
            *case, len(runs), f"{statistics.mean(accuracy):.8f}", f"{statistics.stdev(accuracy):.8f}",
            f"{statistics.mean(f1):.8f}", f"{statistics.stdev(f1):.8f}",
        ))
    write_csv(output / "extended_metrics_summary.csv",
              ("offset_db", "noise_sigma_db", "model", "repeats", "mean_accuracy_pct", "sample_sd_pp",
               "mean_macro_f1_pct", "macro_f1_sample_sd_pp"), summary_rows)
    write_csv(output / "room_recall_summary.csv", ("offset_db", "model", "room", "mean_recall_pct", "sample_sd_pp"),
              ((*key, f"{statistics.mean(values):.8f}", f"{statistics.stdev(values):.8f}")
               for key, values in sorted(recalls_by_case.items())))
    write_csv(output / "room_signal_summary.csv", ("room", "n", "mean_rssi", "sd_scan_mean",
              *(f"rssi_{index}" for index in range(1, FEATURE_COUNT + 1)),
              *(f"centered_rssi_{index}" for index in range(1, FEATURE_COUNT + 1))), signal_rows(samples))


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory / "wifi_localization.txt")
    parser.add_argument("--output-dir", type=Path, default=directory / "results")
    args = parser.parse_args()
    run_extension(read_fingerprints(args.data), args.output_dir)
    print(f"CSV output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
