"""Shared Keras 2.15 checkpoint code for training, evaluation and webcam."""
import io
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from zipfile import ZipFile, is_zipfile

import h5py
import keras
import tensorflow as tf
from keras.layers import Embedding, Layer

from gesture_data import FEATURES, read_classes

@keras.utils.register_keras_serializable(package="CustomLayers")
class PositionalEmbedding(Layer):
    def __init__(self, sequence_length, d_model, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.d_model = d_model
        self.pos_embedding = Embedding(input_dim=sequence_length, output_dim=d_model)

    def call(self, inputs):
        length = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_positions = self.pos_embedding(positions)
        return inputs + embedded_positions

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "d_model": self.d_model,
        })
        return config


def load_checkpoint(path):
    """Keras 2.15 saved HDF5 layer paths with the training OS separator."""
    if not is_zipfile(path):
        raise ValueError(f"{path} isn't a Keras archive. Run git lfs pull for *.keras.")
    with ZipFile(path) as archive:
        weights = io.BytesIO(archive.read("model.weights.h5"))
        with h5py.File(weights, "r+") as groups:
            windows_paths = any("\\" in key for key in groups.keys())
            if windows_paths == (os.sep == "\\"):
                return keras.models.load_model(path, compile=False)
            # Only change group paths in memory. Keep the original checkpoint intact.
            if windows_paths:
                for key in list(groups):
                    if "\\" in key:
                        groups.move(key, key.replace("\\", "/"))
            else:
                paths = []
                groups.visit(paths.append)
                for key in paths:
                    if key.endswith("/vars") and "/" in key[:-5]:
                        groups.move(key, key[:-5].replace("/", "\\") + "/vars")
        with TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.keras"
            with ZipFile(local, "w") as target:
                for name in ("metadata.json", "config.json"):
                    target.writestr(name, archive.read(name))
                target.writestr("model.weights.h5", weights.getvalue())
            return keras.models.load_model(local, compile=False)


def load_bundle(folder):
    folder = Path(folder)
    classes = read_classes(folder / "classes.txt")
    paths = [folder / name for name in ("gesture_model_best.keras", "gesture_model.keras")]
    path = next((p for p in paths if is_zipfile(p)), None)
    if path is None:
        raise ValueError(f"No Keras weights in {folder}. Run git lfs install and git lfs pull.")
    model = load_checkpoint(path)
    if (model.input_shape[2:] != (FEATURES,) or not model.input_shape[1]
            or model.output_shape != (None, len(classes))):
        raise ValueError("Model input or output does not match the 258 features and label file.")
    # Only load a trusted scaler from the same training run.
    with (folder / "scaler.pkl").open("rb") as source:
        scaler = pickle.load(source)
    if scaler.n_features_in_ != FEATURES:
        raise ValueError("This checkpoint requires a scaler with 258 input features.")
    return model, classes, scaler
