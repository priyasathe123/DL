from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_fscore_support
)

MODEL_PATH = Path("models/digit_cnn.keras")
OUTPUT_DIR = Path("outputs")

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run python train.py first.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test[..., None].astype("float32") / 255.0

    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(x_test, batch_size=256, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print("\nMNIST TEST SET METRICS")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (weighted)")
    print(f"Recall   : {recall:.4f} (weighted)")
    print(f"F1-score : {f1:.4f} (weighted)")
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    print("\nCLASSIFICATION REPORT\n")
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=list(range(10))
    )
    fig, ax = plt.subplots(figsize=(9, 8))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("MNIST Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with open(OUTPUT_DIR / "test_metrics.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Accuracy: {accuracy:.4f}\nPrecision (weighted): {precision:.4f}\n"
            f"Recall (weighted): {recall:.4f}\nF1-score (weighted): {f1:.4f}\n\n"
        )
        f.write(report)

    print(f"\nSaved: {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"Saved: {OUTPUT_DIR / 'test_metrics.txt'}")

if __name__ == "__main__":
    main()
