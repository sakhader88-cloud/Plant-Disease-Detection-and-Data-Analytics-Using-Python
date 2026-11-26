"""Train a MobileNetV2 transfer-learning classifier. Run: python src/train.py"""
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import (EPOCHS_FINE, EPOCHS_HEAD, FINE_TUNE_LAYERS, IMG_SIZE,
                    KERAS_MODEL_PATH, LR_FINE, LR_HEAD, MODELS_DIR, SEED)
from data import get_datasets


def build_model(num_classes: int):
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    # MobileNetV2 expects [-1, 1]; rescaling is inside the model so the
    # TFLite model and the API can feed raw 0-255 pixels.
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def main():
    tf.keras.utils.set_random_seed(SEED)
    train_ds, val_ds, test_ds, class_names, y_train = get_datasets()
    print(f"{len(class_names)} classes")

    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)),
                                   y=np.array(y_train))
    class_weight = dict(enumerate(weights))

    model, base = build_model(len(class_names))
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(str(KERAS_MODEL_PATH), save_best_only=True,
                                           monitor="val_accuracy"),
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True,
                                         monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=2),
        tf.keras.callbacks.CSVLogger(str(MODELS_DIR / "history.csv"), append=True),
    ]

    # Phase 1: train the head only
    model.compile(tf.keras.optimizers.Adam(LR_HEAD),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
              class_weight=class_weight, callbacks=cbs)

    # Phase 2: fine-tune the top of the backbone (keep BatchNorm frozen)
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(tf.keras.optimizers.Adam(LR_FINE),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE,
              class_weight=class_weight, callbacks=cbs)

    model.save(KERAS_MODEL_PATH)
    loss, acc = model.evaluate(test_ds)
    print(f"Test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
