"""Convert the Keras model to TFLite (float16) and compare size/accuracy/latency.
Run: python src/convert_tflite.py
"""
import time

import numpy as np
import tensorflow as tf

from config import KERAS_MODEL_PATH, TFLITE_PATH
from data import get_datasets


def convert():
    model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    TFLITE_PATH.write_bytes(converter.convert())
    return model


def tflite_accuracy(test_ds, limit_batches=None):
    interp = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    correct = total = 0
    times = []
    for i, (x, y) in enumerate(test_ds):
        if limit_batches and i >= limit_batches:
            break
        for img, label in zip(x.numpy(), y.numpy()):
            interp.set_tensor(inp["index"], img[None].astype(np.float32))
            t0 = time.perf_counter()
            interp.invoke()
            times.append((time.perf_counter() - t0) * 1000)
            correct += int(np.argmax(interp.get_tensor(out["index"])) == label)
            total += 1
    return correct / total, float(np.mean(times))


def main():
    keras_model = convert()
    _, _, test_ds, _, _ = get_datasets()
    _, keras_acc = keras_model.evaluate(test_ds, verbose=0)
    tfl_acc, latency = tflite_accuracy(test_ds)
    keras_mb = KERAS_MODEL_PATH.stat().st_size / 1e6
    tfl_mb = TFLITE_PATH.stat().st_size / 1e6
    print(f"Keras : {keras_mb:.1f} MB | acc {keras_acc:.4f}")
    print(f"TFLite: {tfl_mb:.1f} MB | acc {tfl_acc:.4f} | {latency:.1f} ms/img")


if __name__ == "__main__":
    main()
