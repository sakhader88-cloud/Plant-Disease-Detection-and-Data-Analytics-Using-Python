"""Per-class metrics + confusion matrix on the test split. Run: python src/evaluate.py"""
import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import KERAS_MODEL_PATH, LABELS_PATH, REPORTS_DIR
from data import get_datasets


def main():
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    _, _, test_ds, class_names, _ = get_datasets()
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)

    y_true, y_pred = [], []
    for x, y in test_ds:
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
        y_true.extend(y.numpy())

    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    (REPORTS_DIR / "classification_report.json").write_text(json.dumps(report, indent=2))
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    print("Saved reports/classification_report.json and confusion_matrix.png")


if __name__ == "__main__":
    main()
