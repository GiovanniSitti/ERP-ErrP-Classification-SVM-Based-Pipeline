from pathlib import Path
from collections import Counter
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Project settings
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "erp_errp_svm_standalone_outputs"

CALIBRATION_FILE = Path(r"C:\Users\sitti\AppData\Local\Temp\ERP_CALIB.mat")
TEST_FILE = Path(r"C:\Users\sitti\AppData\Local\Temp\ERP_TEST.mat")

ERP_EVENTS = {"S 11": -1, "S 12": 1, "S 13": 1}
CLASS_NAMES = {-1: "non-error", 1: "error"}

EPOCH_START_S = -0.2
EPOCH_END_S = 0.8

FEATURE_WINDOWS_S = [
    (0.25, 0.30),
    (0.30, 0.35),
    (0.35, 0.40),
    (0.40, 0.45),
    (0.45, 0.50),
    (0.50, 0.60),
]


# Input handling
def read_eeglab_file(path, variable_name):
    content = loadmat(path, squeeze_me=True, struct_as_record=False)
    eeg = content[variable_name]

    signal = np.asarray(eeg.data, dtype=np.float64)
    sampling_rate = int(round(float(eeg.srate)))
    events = np.atleast_1d(eeg.event)

    channel_names = []
    for channel in np.atleast_1d(getattr(eeg, "chanlocs", [])):
        channel_names.append(str(getattr(channel, "labels", "")))

    return signal, sampling_rate, events, channel_names


def get_erp_events(events):
    latencies = []
    labels = []
    event_codes = []

    for event in events:
        code = str(event.type)
        if code in ERP_EVENTS:
            latencies.append(int(round(float(event.latency))) - 1)
            labels.append(ERP_EVENTS[code])
            event_codes.append(code)

    return np.asarray(latencies), np.asarray(labels), np.asarray(event_codes)


# ERP preparation
def make_epochs(signal, sampling_rate, latencies, labels):
    start_offset = int(round(EPOCH_START_S * sampling_rate))
    end_offset = int(round(EPOCH_END_S * sampling_rate))
    offsets = np.arange(start_offset, end_offset + 1)

    epochs = []
    epoch_labels = []

    for latency, label in zip(latencies, labels):
        sample_indices = latency + offsets
        if sample_indices[0] < 0 or sample_indices[-1] >= signal.shape[1]:
            continue

        epoch = signal[:, sample_indices]
        epoch = epoch - epoch.mean(axis=1, keepdims=True)
        epochs.append(epoch)
        epoch_labels.append(label)

    return np.stack(epochs), np.asarray(epoch_labels), offsets


def approximate_entropy(values, order=2):
    values = np.asarray(values, dtype=float)
    n_samples = values.size
    if n_samples <= order + 2:
        return 0.0

    tolerance = 0.2 * np.std(values)
    if tolerance == 0:
        return 0.0

    def pattern_similarity(pattern_order):
        patterns = np.array(
            [values[index : index + pattern_order] for index in range(n_samples - pattern_order + 1)]
        )
        distances = np.max(np.abs(patterns[:, None, :] - patterns[None, :, :]), axis=2)
        probabilities = np.mean(distances <= tolerance, axis=0)
        return np.mean(np.log(probabilities + 1e-12))

    return float(pattern_similarity(order) - pattern_similarity(order + 1))


def extract_erp_features(epochs, sampling_rate, offsets, channel_names):
    feature_rows = []
    feature_names = []

    if not channel_names:
        channel_names = [f"Ch {index + 1}" for index in range(epochs.shape[1])]

    window_indices = []
    for start_s, end_s in FEATURE_WINDOWS_S:
        start_index = int(round(start_s * sampling_rate)) - offsets[0]
        end_index = int(round(end_s * sampling_rate)) - offsets[0]
        window_indices.append((start_s, end_s, np.arange(start_index, end_index + 1)))

    for start_s, end_s, _ in window_indices:
        window_name = f"{int(start_s * 1000)}-{int(end_s * 1000)} ms"
        for channel in channel_names:
            feature_names.append(f"{channel} mean {window_name}")
            feature_names.append(f"{channel} entropy {window_name}")
            feature_names.append(f"{channel} peak {window_name}")

    for epoch in epochs:
        features = []
        for _, _, indices in window_indices:
            segment = epoch[:, indices]
            means = segment.mean(axis=1)
            entropies = np.array([approximate_entropy(channel_signal) for channel_signal in segment])
            peaks = segment.max(axis=1)

            for channel_index in range(epoch.shape[0]):
                features.append(means[channel_index])
                features.append(entropies[channel_index])
                features.append(peaks[channel_index])

        feature_rows.append(features)

    return np.asarray(feature_rows), feature_names


# Classification
def create_classifier():
    return Pipeline(
        [
            ("standardization", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="linear",
                    C=1.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def compute_metrics(true_labels, predicted_labels):
    tn, fp, fn, tp = confusion_matrix(true_labels, predicted_labels, labels=[-1, 1]).ravel()
    accuracy = accuracy_score(true_labels, predicted_labels)

    return {
        "accuracy_percent": 100 * accuracy,
        "sensitivity_error_percent": 100 * recall_score(true_labels, predicted_labels, pos_label=1),
        "specificity_non_error_percent": 100 * recall_score(true_labels, predicted_labels, pos_label=-1),
        "balanced_accuracy_percent": 100 * balanced_accuracy_score(true_labels, predicted_labels),
        "misclassification_percent": 100 * (1 - accuracy),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# Visualization
def plot_event_counts(train_labels, test_labels, output_path):
    x = np.arange(2)
    width = 0.35
    train_counts = [np.sum(train_labels == -1), np.sum(train_labels == 1)]
    test_counts = [np.sum(test_labels == -1), np.sum(test_labels == 1)]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(x - width / 2, train_counts, width, label="Calibration", color="#d7d7d7", edgecolor="black")
    ax.bar(x + width / 2, test_counts, width, label="Test", color="#858585", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(["S 11\nnon-error", "S 12 / S 13\nerror"])
    ax.set_ylabel("Number of events")
    ax.set_title("ERP Event Distribution")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_average_erps(epochs, labels, sampling_rate, offsets, channel_names, output_path):
    selected_channels = ["Fz", "Cz", "CPz", "Pz"]
    selected_indices = [channel_names.index(channel) for channel in selected_channels if channel in channel_names]

    if len(selected_indices) < 4:
        selected_indices = list(range(min(4, epochs.shape[1])))
        selected_channels = [channel_names[index] for index in selected_indices]

    time_axis = offsets / sampling_rate
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), sharex=True)
    axes = axes.ravel()

    for ax, channel_index, channel_name in zip(axes, selected_indices, selected_channels):
        non_error_average = epochs[labels == -1, channel_index].mean(axis=0)
        error_average = epochs[labels == 1, channel_index].mean(axis=0)

        ax.plot(time_axis, non_error_average, color="#2f665e", linewidth=1.9, label="S 11 / non-error")
        ax.plot(time_axis, error_average, color="#c44e52", linewidth=1.9, label="S 12-S 13 / error")
        ax.axvline(0, color="black", linewidth=0.9)
        ax.axhline(0, color="#bdbdbd", linewidth=0.7)
        ax.set_title(channel_name, fontsize=12, weight="bold")
        ax.set_xlabel("Time from event (s)")
        ax.set_ylabel("Amplitude")
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels_text = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_text, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Average Event-Related Potentials in Test Data", y=1.035, fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(true_labels, predicted_labels, output_path):
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[-1, 1])

    fig, ax = plt.subplots(figsize=(5.8, 5.1))
    image = ax.imshow(matrix, cmap="Greys")
    ax.set_title("ERP-SVM Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["non-error", "error"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["non-error", "error"])

    threshold = matrix.max() / 2
    for row in range(2):
        for col in range(2):
            text_color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=16, weight="bold", color=text_color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_feature_importance(classifier, x_test, y_test, feature_names, output_path):
    result = permutation_importance(
        classifier,
        x_test,
        y_test,
        scoring="balanced_accuracy",
        n_repeats=20,
        random_state=42,
    )

    importances = result.importances_mean
    top_indices = np.argsort(importances)[-15:]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ax.barh(np.arange(len(top_indices)), importances[top_indices], color="#8a8a8a", edgecolor="black")
    ax.set_yticks(np.arange(len(top_indices)))
    ax.set_yticklabels([feature_names[index] for index in top_indices], fontsize=8.5)
    ax.set_xlabel("Permutation importance")
    ax.set_title("Most Useful ERP Features for SVM Classification")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


# Pipeline
def run_pipeline():
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_signal, train_fs, train_events, channel_names = read_eeglab_file(CALIBRATION_FILE, "ERP_CALIB")
    test_signal, test_fs, test_events, test_channel_names = read_eeglab_file(TEST_FILE, "ERP_TEST")

    if train_fs != test_fs:
        raise RuntimeError("Calibration and test files have different sampling rates.")

    if not channel_names:
        channel_names = test_channel_names

    train_latencies, train_raw_labels, train_event_codes = get_erp_events(train_events)
    test_latencies, test_raw_labels, test_event_codes = get_erp_events(test_events)

    train_epochs, train_labels, epoch_offsets = make_epochs(train_signal, train_fs, train_latencies, train_raw_labels)
    test_epochs, test_labels, test_offsets = make_epochs(test_signal, test_fs, test_latencies, test_raw_labels)

    if not np.array_equal(epoch_offsets, test_offsets):
        raise RuntimeError("Calibration and test epochs have different time axes.")

    x_train, feature_names = extract_erp_features(train_epochs, train_fs, epoch_offsets, channel_names)
    x_test, _ = extract_erp_features(test_epochs, test_fs, epoch_offsets, channel_names)

    classifier = create_classifier()
    classifier.fit(x_train, train_labels)
    predictions = classifier.predict(x_test)
    metrics = compute_metrics(test_labels, predictions)

    predictions_table = pd.DataFrame(
        {
            "true_label": test_labels,
            "predicted_label": predictions,
            "true_class": [CLASS_NAMES[label] for label in test_labels],
            "predicted_class": [CLASS_NAMES[label] for label in predictions],
        }
    )

    results_table = pd.DataFrame(
        [
            ("project", "ERP-based ErrP classification with SVM"),
            ("calibration_file", str(CALIBRATION_FILE)),
            ("test_file", str(TEST_FILE)),
            ("classifier", "StandardScaler + linear SVM"),
            ("sampling_rate_hz", train_fs),
            ("channels", train_epochs.shape[1]),
            ("epoch_window_s", f"{EPOCH_START_S} to {EPOCH_END_S}"),
            ("feature_windows_s", str(FEATURE_WINDOWS_S)),
            ("training_events", len(train_labels)),
            ("test_events", len(test_labels)),
            ("features_per_epoch", x_train.shape[1]),
            ("training_event_counts", dict(Counter(str(code) for code in train_event_codes))),
            ("test_event_counts", dict(Counter(str(code) for code in test_event_codes))),
            *metrics.items(),
        ],
        columns=["metric", "value"],
    )

    results_table.to_csv(OUTPUT_DIR / "erp_errp_svm_results.csv", index=False)
    predictions_table.to_csv(OUTPUT_DIR / "erp_errp_svm_predictions.csv", index=False)

    plot_event_counts(train_labels, test_labels, OUTPUT_DIR / "figure_1_event_distribution.png")
    plot_average_erps(test_epochs, test_labels, train_fs, epoch_offsets, channel_names, OUTPUT_DIR / "figure_2_average_erps.png")
    plot_confusion_matrix(test_labels, predictions, OUTPUT_DIR / "figure_3_confusion_matrix.png")
    plot_feature_importance(classifier, x_test, test_labels, feature_names, OUTPUT_DIR / "figure_4_feature_importance.png")

    print("ERP ErrP SVM project completed.")
    print(f"Training events: {len(train_labels)}")
    print(f"Test events: {len(test_labels)}")
    print(f"Features per epoch: {x_train.shape[1]}")
    print(f"Accuracy: {metrics['accuracy_percent']:.2f}%")
    print(f"Sensitivity error: {metrics['sensitivity_error_percent']:.2f}%")
    print(f"Specificity non-error: {metrics['specificity_non_error_percent']:.2f}%")
    print(f"Misclassification: {metrics['misclassification_percent']:.2f}%")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_pipeline()
