import argparse
import glob
import time
import winsound

import numpy as np
import pandas as pd
import serial
from sklearn.model_selection import train_test_split

ACC_RANGE = 4.0 #in g:s, specified by sensor datasheet
MAX_BATCH = 3

SOUNDS = {"O": "final_project/sounds/expecto.wav", "Z": "final_project/sounds/avada.wav"}

def parse_args():
    p = argparse.ArgumentParser(description="Stream training data to the board")
    p.add_argument("--port", required=True, help="Serial port that arduino is connected to")
    p.add_argument("--data", default="final_project/data/raw/*.csv", help="CSV files to load")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=3, help=f"gestures per batch, at most {MAX_BATCH}")
    p.add_argument("--seed", type=int, default=42)
    args= p.parse_args()
    if not 1 <= args.batch <= MAX_BATCH:
        p.error(f"--batch must be between 1 and {MAX_BATCH}")
    return args

def load_data(pattern):
    """accelerometer data ONLY, channels last eg (ax0, ay0, az0, ax1, ...), divided by ACC_RANGE. One row per gesture"""
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    df = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    n_steps = sum(c.startswith("ax") for c in df.columns)
    cols = [f"{c}{t}" for t in range(n_steps) for c in ("ax", "ay", "az")] #ax0, ay0, az0, ax1 .... reordered for concated data
    X = df[cols].to_numpy(dtype=np.float32) / ACC_RANGE
    y = df["label"].to_numpy(dtype=np.uint8)
    return X, y

def read_line(ser):
    return ser.readline().decode(errors="ignore").strip()

def wait_until_ready(ser):
    """Print the borads startup output until it saus '# ready' """
    deadline = time.time() + 10
    while time.time() < deadline:
        line = read_line(ser=ser)
        if line:
            print(" board:", line)
        if line == "# ready":
            return
    print("no '# ready' detected from the board. If it was running, it keeps its current weights." \
            "press reset and run again for fresh start")

def send_batch(ser: serial.Serial, X_batch, y_batch, max_tries=3, cmd=b"T"):
    """Send one batch, wait for the board's OK, and return the loss it printed.
    resend if the board reports lost data (apparently known USB bug on this board)."""

    msg = cmd + bytes([len(y_batch)]) + y_batch.tobytes() + X_batch.astype("<f4").tobytes()
    for attempt in range(max_tries):
        ser.write(msg)
        loss = None
        while True:
            line = read_line(ser=ser)
            if not line:
                raise SystemExit("no reply from board (timeout)")
            if line == "OK":
                return loss
            if line.startswith("ERR data"):
                print(f" board lost data ({line}), resending")
                break #leave while loop and try again
            if line.startswith("ERR"):
                raise SystemExit(f"Board reported: {line}")
            if line.startswith("loss"):
                loss = float(line.split()[1])
            else:
                print(" board:", line)
    raise SystemExit(f"Batch failed {max_tries} times")

def main():
    args = parse_args()
    X, y = load_data(args.data)

    #70% training, 30% validation
    idx_train, idx_eval = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=args.seed)
    print(f"Training on {len(idx_train)} of {len(y)} gestures, batch {args.batch}, "
          f"{args.epochs} eopchs")

    ser = serial.Serial(args.port, 115200, timeout=30) 
    wait_until_ready(ser=ser)

    rng = np.random.default_rng(args.seed)
    try:
        for epoch in range(1, args.epochs + 1):
            order = rng.permutation(idx_train)
            losses = []
            start = time.perf_counter()
            n_batches = (len(order) + args.batch - 1) // args.batch
            for i in range(0, len(order), args.batch):
                print(f"\r epoch {epoch:3d} batch {i // args.batch + 1}/{n_batches}", end="", flush=True)
                b = order[i:i + args.batch]
                losses.append(send_batch(ser, X[b], y[b], max_tries=5))
            elapsed = time.perf_counter() - start
            print(f"\repoch {epoch:3d} mean batch loss {np.mean(losses):.4f}      ({elapsed:.1f} s)")
        for i in range(0, len(idx_eval), 3):
            b = idx_eval[i: i + 3]
            send_batch(ser, X[b], y[b], cmd=b"E")
        
        ser.write(b"R")#report the validation result
        while True:
                line = read_line(ser=ser)
                if not line or line == "OK":
                    break
                print(" board:", line)

        ser.write(b"L") #start live prediction

        print("Live mode: draw gestures, Ctrl+C to stop")
        while True:
            line = read_line(ser=ser)
            if line and line != "OK":
                print(" board:", line)
                spell = line.split()[0]
                if spell in SOUNDS:
                    winsound.PlaySound(SOUNDS[spell], winsound.SND_ASYNC)

     
    except KeyboardInterrupt:
        print("\nStopeed.")
    finally:
        ser.close()

if __name__ == "__main__":
    main()
