"""Train the webcam Keras model from labeled videos, including real Idle clips."""
import json
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
import keras
from keras.models import Model
from keras.layers import (
    Input, Dense, Dropout, LayerNormalization, MultiHeadAttention, Add,
    GlobalAveragePooling1D, GlobalMaxPooling1D, Concatenate,
)
from gesture_model import PositionalEmbedding, load_checkpoint
from gesture_data import FEATURES, inventory, make_dataset, read_classes, split_clips


def build_model(input_shape, num_classes, d_model=64, num_heads=4, ffn_dim=128, dropout_rate=0.2):
    """
    Transformer Encoder architecture for time-series landmark sequence classification.
    """
    inputs = Input(shape=input_shape, name="sequence_input")  # (seq_len, num_features)
    seq_len = input_shape[0]

    # 1. Feature Projection: Project landmark dimension (258) to d_model (64)
    x = Dense(d_model, name="feature_projection")(inputs)

    # 2. Add Positional Embedding
    x = PositionalEmbedding(sequence_length=seq_len, d_model=d_model, name="positional_embedding")(x)
    x = Dropout(dropout_rate)(x)

    # 3. Transformer Encoder Block 1
    attn_output_1 = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, name="mha_1")(x, x)
    attn_output_1 = Dropout(dropout_rate)(attn_output_1)
    x1 = LayerNormalization(epsilon=1e-6, name="layer_norm_1")(Add()([x, attn_output_1]))

    # Feed-Forward Network 1
    ffn_1 = Dense(ffn_dim, activation="relu", name="ffn_dense_1")(x1)
    ffn_1 = Dropout(dropout_rate)(ffn_1)
    ffn_1 = Dense(d_model, name="ffn_dense_2")(ffn_1)
    ffn_1 = Dropout(dropout_rate)(ffn_1)
    x1 = LayerNormalization(epsilon=1e-6, name="layer_norm_2")(Add()([x1, ffn_1]))

    # 4. Transformer Encoder Block 2
    attn_output_2 = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, name="mha_2")(x1, x1)
    attn_output_2 = Dropout(dropout_rate)(attn_output_2)
    x2 = LayerNormalization(epsilon=1e-6, name="layer_norm_3")(Add()([x1, attn_output_2]))

    # Feed-Forward Network 2
    ffn_2 = Dense(ffn_dim, activation="relu", name="ffn_dense_3")(x2)
    ffn_2 = Dropout(dropout_rate)(ffn_2)
    ffn_2 = Dense(d_model, name="ffn_dense_4")(ffn_2)
    ffn_2 = Dropout(dropout_rate)(ffn_2)
    x2 = LayerNormalization(epsilon=1e-6, name="layer_norm_4")(Add()([x2, ffn_2]))

    # 5. Combined Pooling (Global Average + Global Max) & Classification Head
    gap = GlobalAveragePooling1D(name="global_avg_pooling")(x2)
    gmp = GlobalMaxPooling1D(name="global_max_pooling")(x2)
    x = Concatenate(name="pooled_concat")([gap, gmp])
    x = Dense(128, activation="relu", name="classifier_dense_1")(x)
    x = Dropout(0.3, name="classifier_dropout_1")(x)
    x = Dense(64, activation="relu", name="classifier_dense_2")(x)
    x = Dropout(0.2, name="classifier_dropout_2")(x)

    outputs = Dense(num_classes,
                    activation="softmax" if num_classes > 1 else "sigmoid",
                    name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="Transformer_Gesture_Classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy" if num_classes > 1 else "binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train Transformer gesture model.")
    parser.add_argument("--keypoints_dir", type=str, default="./Dataset_Keypoints")
    parser.add_argument("--epochs",        type=int, default=200)
    parser.add_argument("--batch_size",    type=int, default=16)
    parser.add_argument("--seq_len",       type=int, default=30)
    parser.add_argument("--aug_target",    type=int, default=40,
                        help="Minimum samples per class after augmentation (default 40)")
    parser.add_argument("--classes",       type=str, default=None,
                        help="Comma-separated class names to train on")
    parser.add_argument("--no_augment",    action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("trained"),
                        help="New directory for the model, label map, scaler and validation split")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.seq_len) <= 0:
        parser.error("epochs, batch_size and seq_len must be positive")
    keras.utils.set_random_seed(42)
    classes = read_classes()
    if args.classes:
        selected = {c.strip() for c in args.classes.split(",")} | {"Idle"}
        if len(selected) < 2 or selected.difference(classes):
            parser.error("Select gesture names from classes.txt. Idle is always included.")
        classes = [c for c in classes if c in selected]
    root = Path(args.keypoints_dir)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Choose a new --output-dir to keep older models and scalers together.")
    try:
        files = inventory(root, classes)
        missing = [name for name, items in files.items() if len(items) < 2]
        if missing:
            parser.error("Need at least two real recordings per class. Missing or sparse: "
                         + ", ".join(missing))
        train_files, val_files = split_clips(files)
        X_train, y_train = make_dataset(train_files, args.seq_len, not args.no_augment, args.aug_target)
        X_val, y_val = make_dataset(val_files, args.seq_len)
    except ValueError as exc:
        parser.error(str(exc))
    num_classes = len(classes)
    print(f"Train: {len(X_train)} windows. Validation: {len(X_val)} windows from separate videos.")
    output.mkdir(exist_ok=True, parents=True)
    manifest = {name: [f.relative_to(root).as_posix() for f in paths]
                for name, paths in val_files.items()}
    (output / "validation.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    # 3. Normalize (fit on train only — no data leakage)
    n_feat   = X_train.shape[2]
    scaler   = StandardScaler()
    X_tr_n   = scaler.fit_transform(X_train.reshape(-1, n_feat)).reshape(X_train.shape).astype(np.float32)
    X_val_n  = scaler.transform(X_val.reshape(-1, n_feat)).reshape(X_val.shape).astype(np.float32)
    with open(output / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Scaler saved → 'scaler.pkl'")

    # 4. Class weights
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(np.unique(y_train), cw)}
    print(f"Class weights: {class_weights}")

    # 5. Build model
    model = build_model((args.seq_len, FEATURES), num_classes)
    model.summary()

    # 6. Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=30,
            restore_best_weights=True, verbose=1, mode="max"
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=12,
            min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(output / "gesture_model_best.keras"), monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=0
        ),
    ]

    # 7. Train
    history = model.fit(
        X_tr_n, y_train,
        validation_data=(X_val_n, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # 8. Save
    model.save(str(output / "gesture_model.keras"))
    with (output / "model_config.pkl").open("wb") as f:
        pickle.dump({"seq_len": args.seq_len, "model_type": "keras"}, f)
    print(f"Saved Keras model bundle in {output}")

    # 9. Report on the same checkpoint used by the webcam.
    model = load_checkpoint(output / "gesture_model_best.keras")
    preds = np.argmax(model.predict(X_val_n, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_val, preds, target_names=classes, zero_division=0))

    # 10. Curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history.history["accuracy"],     label="Train")
    ax[0].plot(history.history["val_accuracy"], label="Val")
    ax[0].set_title("Accuracy"); ax[0].legend()
    ax[1].plot(history.history["loss"],     label="Train")
    ax[1].plot(history.history["val_loss"], label="Val")
    ax[1].set_title("Loss"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(output / "training_curves.png")
    plt.close()
    print("Training curves → 'training_curves.png'")


if __name__ == "__main__":
    main()
