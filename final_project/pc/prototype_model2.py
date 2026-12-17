import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

LABEL_NAMES = ["O", "Z"]
ACC_RANGE = 4.0 #in g, accelerometer range set byt the arduino LSM9DS1 lib
GYRO_RANGE = 2000.0 #range in deg/s

def parse_args():
    p = argparse.ArgumentParser(description="Train small test CNN on data")
    p.add_argument("--data", default=os.path.join("final_project", "data", "raw", "*.csv"),
                   help="Path to training data, default all raw data in data/raw")
    p.add_argument("--gyro", action="store_true", help="Bool to inlucde gyroscope data, default False")
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=os.path.join("final_project", "results"))
    return p.parse_args()

def load_data(pattern, use_gyro):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No files match {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    n_samples = sum(1 for c in df.columns if c.startswith("ax"))
    channels = ["ax", "ay", "az"] + (["gx", "gy", "gz"] if use_gyro else [])
    cols = [f"{c}{t}" for t in range(n_samples) for c in channels]
    X = df[cols].to_numpy(dtype=np.float32).reshape(len(df), n_samples, len(channels))

    X[:, :, :3] /= ACC_RANGE
    if use_gyro:
        X[:, :, 3:] /= GYRO_RANGE
    
    X = X[:, np.newaxis, :, :] #new datashape, (N, 1, samples, channels), one pixel tall image
    y = df["label"].to_numpy()
    info = df[["label_name", "session", "sample_id"]]
    print(f"Loaded {len(df)} gestures from {len(files)} files: " 
          f"{n_samples} samples in x {len(channels)} channels")
    return X, y, info

def build_model(input_shape, n_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(8, kernel_size=(1, 5), activation='relu'),
        tf.keras.layers.MaxPool2D(pool_size=(1,2)),
        tf.keras.layers.Conv2D(8, kernel_size=(1,5), activation='relu'),
        tf.keras.layers.MaxPool2D(pool_size=(1,2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    X, y, info = load_data(args.data, args.gyro)
    idx = np.arange(len(y))

    idx_train, idx_rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=args.seed)
    idx_val, idx_test = train_test_split(idx_rest, test_size=0.5, stratify=y[idx_rest], random_state=args.seed)

    print(f"train {len(idx_train)}, validation {len(idx_val)}, test {len(idx_test)}")

    model = build_model(X.shape[1:], len(LABEL_NAMES))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                                            patience=15,
                                            restore_best_weights=True)
    history = model.fit(X[idx_train], y[idx_train],
                        validation_data=(X[idx_val], y[idx_val]),
                        epochs=args.epochs, batch_size=args.batch,
                        callbacks=[stop], verbose=2)

    loss, acc = model.evaluate(X[idx_test], y[idx_test], verbose=0)
    pred = model.predict(X[idx_test], verbose=0).argmax(axis=1)
    cm=confusion_matrix(y[idx_test], pred, labels=range(len(LABEL_NAMES)))

    print(f"\nTest accuracy: {acc:.3f} loss: {loss:.3f}")
    print(f"Confusion matrix (rows = true, columns = predicted: ")
    print("      " + "  ".join(f"{n:>3}" for n in LABEL_NAMES))
    for name, row in zip(LABEL_NAMES, cm):
        print(f"  {name:>3} " + "  ".join(f"{v:>3}" for v in row))

    wrong = idx_test[pred != y[idx_test]]
    if len(wrong):
        print("Missclassified: ")
        print(info.iloc[wrong].to_string(index=False))

    tag = "acc_gyro" if args.gyro else "acc"
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for key, a in (("loss", ax[0]), ("accuracy", ax[1])):
        a.plot(history.history[key], label="train")
        a.plot(history.history[f"val_{key}"], label="validation")
        a.set_xlabel("epoch")
        a.set_title(key)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"prototype_{tag}_curves.png"))
    model.save(os.path.join(args.out_dir, f"prototype_{tag}.keras"))
    print(f"\nSaved curves and model to {args.out_dir}")
    
    
if __name__ == "__main__":
    main()