"""Evaluate Wi-Fi fingerprint classifiers under common RSSI shifts (Python 3.8+)."""

import argparse
import csv
import math
import random
import statistics
from collections import Counter
from heapq import nsmallest
from pathlib import Path


LABELS = (1, 2, 3, 4)
SEEDS = (11, 23, 37, 53, 71)
OFFSETS_DB = (0, 3, 6, 9)
TRAIN_PER_CLASS = 350
FEATURE_COUNT = 7
MODEL_NAMES = ("nearest_centroid", "raw_1nn", "raw_5nn", "centered_5nn")


def read_fingerprints(path):
    samples = []
    with path.open(encoding="utf-8-sig") as data:
        for line_number, line in enumerate(data, start=1):
            values = tuple(map(int, line.split()))
            if len(values) != FEATURE_COUNT + 1 or values[-1] not in LABELS:
                raise ValueError(f"Invalid fingerprint at line {line_number}")
            samples.append((values[:-1], values[-1]))

    counts = Counter(label for _, label in samples)
    if counts != {label: 500 for label in LABELS}:
        raise ValueError(f"Expected 500 samples per room, found {dict(counts)}")
    return samples


def stratified_split(samples, seed):
    random_generator = random.Random(seed)
    training_ids, test_ids = [], []
    for label in LABELS:
        room_ids = [index for index, sample in enumerate(samples) if sample[1] == label]
        random_generator.shuffle(room_ids)
        training_ids.extend(room_ids[:TRAIN_PER_CLASS])
        test_ids.extend(room_ids[TRAIN_PER_CLASS:])
    return sorted(training_ids), sorted(test_ids)


def centered_fingerprint(features):
    # Calculate 7 * (x - mean(x)) exactly. A positive common scale preserves
    # Euclidean neighbor rankings and integer arithmetic prevents rounding ties.
    total = sum(features)
    return tuple(FEATURE_COUNT * value - total for value in features)


def fit_centroids(training):
    samples_by_label = {
        label: [features for _, features, room in training if room == label]
        for label in LABELS
    }
    return {
        label: tuple(statistics.mean(column) for column in zip(*samples_by_label[label]))
        for label in LABELS
    }


def predict_centroid(query, centroids):
    return min(LABELS, key=lambda label: (math.dist(query, centroids[label]), label))


def five_neighbors(query, training):
    # Equidistant training rows are ordered by their original file row.
    distances = (
        (math.dist(query, features), row_id, label)
        for row_id, features, label in training
    )
    return nsmallest(5, distances)


def vote(neighbors):
    counts = Counter(label for _, _, label in neighbors)
    # The nearest member decides when multiple rooms get the same vote count.
    return max((label for _, _, label in neighbors), key=counts.__getitem__)


def confusion_matrix(actual, predicted):
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for truth, result in zip(actual, predicted):
        matrix[truth - 1][result - 1] += 1
    return matrix


def macro_f1_percent(matrix):
    room_f1 = []
    for index, row in enumerate(matrix):
        true_count, predicted_count = sum(row), sum(column[index] for column in matrix)
        room_f1.append(2 * row[index] / (true_count + predicted_count))
    return 100 * statistics.mean(room_f1)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def run_experiment(samples, output_dir):
    all_results = []
    all_confusions = []
    overlap_rows = []
    for seed in SEEDS:
        training_ids, test_ids = stratified_split(samples, seed)
        training = [(index, *samples[index]) for index in training_ids]
        test = [samples[index] for index in test_ids]
        actual = [label for _, label in test]
        training_features = {features for _, features, _ in training}
        overlap = sum(features in training_features for features, _ in test)
        overlap_rows.append((seed, len(training), len(test), overlap))

        centroids = fit_centroids(training)
        centered_training = [
            (index, centered_fingerprint(features), label)
            for index, features, label in training
        ]
        centered_predictions = [
            vote(five_neighbors(centered_fingerprint(features), centered_training))
            for features, _ in test
        ]

        for offset in OFFSETS_DB:
            predictions = {model: [] for model in MODEL_NAMES}
            for features, _ in test:
                query = tuple(value + offset for value in features)
                if centered_fingerprint(query) != centered_fingerprint(features):
                    raise AssertionError("Common shift changed a centered fingerprint")
                neighbors = five_neighbors(query, training)
                predictions["nearest_centroid"].append(predict_centroid(query, centroids))
                predictions["raw_1nn"].append(neighbors[0][-1])
                predictions["raw_5nn"].append(vote(neighbors))

            # A shared shift cancels exactly. The validated clean predictions
            # are the predictions for all tested offsets in this model.
            predictions["centered_5nn"] = centered_predictions
            for model, predicted in predictions.items():
                matrix = confusion_matrix(actual, predicted)
                correct = sum(matrix[index][index] for index in range(len(LABELS)))
                all_results.append((seed, offset, model, correct, len(test), macro_f1_percent(matrix)))
                if seed == SEEDS[0] and offset in (0, OFFSETS_DB[-1]):
                    for truth, row in zip(LABELS, matrix):
                        all_confusions.append((seed, offset, model, truth, *row))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "metrics_by_run.csv",
        ("seed", "offset_db", "model", "correct", "test_n", "accuracy_pct", "macro_f1_pct"),
        (
            (seed, offset, model, correct, total, f"{100 * correct / total:.8f}", f"{macro_f1:.8f}")
            for seed, offset, model, correct, total, macro_f1 in all_results
        ),
    )
    summary_rows = []
    for offset in OFFSETS_DB:
        for model in MODEL_NAMES:
            metrics = [
                (100 * correct / total, macro_f1)
                for _, result_offset, result_model, correct, total, macro_f1 in all_results
                if result_offset == offset and result_model == model
            ]
            accuracies, macro_f1_values = zip(*metrics)
            mean = statistics.mean(accuracies)
            sample_sd = statistics.stdev(accuracies)
            mean_f1 = statistics.mean(macro_f1_values)
            sample_sd_f1 = statistics.stdev(macro_f1_values)
            summary_rows.append(
                (offset, model, len(metrics), f"{mean:.8f}", f"{sample_sd:.8f}",
                 f"{mean_f1:.8f}", f"{sample_sd_f1:.8f}")
            )
            print(
                f"{offset:+d} dB  {model:>16}  "
                f"accuracy {mean:6.2f}% ± {sample_sd:.2f} pp  "
                f"macro-F1 {mean_f1:6.2f}% ± {sample_sd_f1:.2f} pp"
            )
    write_csv(
        output_dir / "metrics_summary.csv",
        ("offset_db", "model", "repeats", "mean_accuracy_pct", "sample_sd_pp",
         "mean_macro_f1_pct", "macro_f1_sample_sd_pp"),
        summary_rows,
    )
    write_csv(
        output_dir / "confusion_seed_11.csv",
        ("seed", "offset_db", "model", "true_room", *(f"pred_room_{room}" for room in LABELS)),
        all_confusions,
    )
    write_csv(
        output_dir / "split_checks.csv",
        ("seed", "train_n", "test_n", "test_fingerprints_exactly_matching_train"),
        overlap_rows,
    )


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=script_dir / "wifi_localization.txt")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "results")
    arguments = parser.parse_args()
    samples = read_fingerprints(arguments.data)
    run_experiment(samples, arguments.output_dir)
    print(f"CSV output: {arguments.output_dir.resolve()}")


if __name__ == "__main__":
    main()
