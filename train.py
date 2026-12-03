from pathlib import Path
import json
import tensorflow as tf
import matplotlib.pyplot as plt

SEED = 42
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
EPOCHS = 12
BATCH_SIZE = 128

def main():
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading MNIST dataset. The first run may download it from Keras.")
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Reserve 10% of the original training data for validation.
    x_train, x_val = x_train_full[:-6000], x_train_full[-6000:]
    y_train, y_val = y_train_full[:-6000], y_train_full[-6000:]

    # Add a channel dimension and scale grayscale pixels to [0, 1].
    x_train = x_train[..., None].astype("float32") / 255.0
    x_val = x_val[..., None].astype("float32") / 255.0
    x_test = x_test[..., None].astype("float32") / 255.0

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="mnist_digit_cnn")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "digit_cnn.keras"),
            monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # Save the best model and metadata.
    model.save(MODEL_DIR / "digit_cnn.keras")
    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump([str(i) for i in range(10)], f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Training accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Training loss")
    axes[1].plot(history.history["val_loss"], label="Validation loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    print("\nTraining completed.")
    print(f"Model: {MODEL_DIR / 'digit_cnn.keras'}")
    print(f"Training curves: {OUTPUT_DIR / 'training_curves.png'}")
    print(f"Test samples reserved for final evaluation: {len(x_test)}")

if __name__ == "__main__":
    main()
