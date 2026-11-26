"""Dataset loading: builds train/val/test tf.data pipelines from a folder-per-class dataset."""
import json
import random
from pathlib import Path

import tensorflow as tf

from config import (BATCH_SIZE, DATA_DIR, IMG_SIZE, LABELS_PATH, MODELS_DIR,
                    SEED, TEST_SPLIT, VAL_SPLIT)

AUTOTUNE = tf.data.AUTOTUNE


def list_files_and_labels(data_dir: Path = DATA_DIR):
    class_names = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    files, labels = [], []
    for idx, cls in enumerate(class_names):
        for f in (data_dir / cls).iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                files.append(str(f))
                labels.append(idx)
    return files, labels, class_names


def stratified_split(files, labels):
    """Stratified split so every class appears in train/val/test."""
    from sklearn.model_selection import train_test_split
    f_tr, f_tmp, y_tr, y_tmp = train_test_split(
        files, labels, test_size=VAL_SPLIT + TEST_SPLIT,
        stratify=labels, random_state=SEED)
    rel_test = TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    f_val, f_te, y_val, y_te = train_test_split(
        f_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=SEED)
    return (f_tr, y_tr), (f_val, y_val), (f_te, y_te)


def _load(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label  # raw 0-255 pixels; the model rescales internally


AUGMENT = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.2),
], name="augmentation")


def make_ds(files, labels, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if training:
        ds = ds.shuffle(len(files), seed=SEED)
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE)
    if training:
        ds = ds.map(lambda x, y: (AUGMENT(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def get_datasets():
    files, labels, class_names = list_files_and_labels()
    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    LABELS_PATH.write_text(json.dumps(class_names, indent=2))
    (tr, val, te) = stratified_split(files, labels)
    return (make_ds(*tr, True), make_ds(*val, False), make_ds(*te, False),
            class_names, tr[1])
