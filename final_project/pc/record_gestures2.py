"""record gestures form gesture_capture.ino into a CSV file, one row per gesture.

example: 
    uv run record_gestures.py --port COM6 --label O --person philip --board A

close arduino serial monitor first, otherwise the port is busy.
needs pyserial, added in uv project    
"""
import argparse
import csv
import datetime
import os
import sys

import serial

LABELS = {"O": 0, "Z": 1}
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
META = ["label", "label_name", "person", "board", "session", "sample_id"]


def parse_args():
    p = argparse.ArgumentParser(description="Record gestures to CSV")
    p.add_argument("--port", required=True, help="serial port, eg COM6")
    p.add_argument("--label", required=True, choices=LABELS.keys(), help="gesture being recorded")
    p.add_argument("--person", required=True, help="person recording gesture")
    p.add_argument("--board", required=True, help="which board, eg A or B")
    p.add_argument("--session", default=datetime.date.today().isoformat(),
                   help="session name (default: todays date), eg test1 for test data")
    p.add_argument("--count", type=int, default=None, help="stop after this many kept gestures")
    p.add_argument("--out-dir", default=os.path.join("final_project", "data", "raw"), help="output folder")
    return p.parse_args()

def read_line(ser):
    return ser.readline().decode(errors="ignore").strip()

def get_settings(ser: serial.Serial):
    "ask boar for settings and return number of samples per gesture"
    for _ in range (5):
        ser.reset_input_buffer()
        ser.write(b"i")
        n_samples = None
        for _ in range(20):
            line = read_line(ser=ser)
            if line.startswith("ERROR"):
                sys.exit(f"Board reported: {line}")
            if line.startswith("#"):
                print(line)
            if line.startswith("# samples per gesture"):
                n_samples = int(line.split(":")[1])
            if line == "# ready :^]" and n_samples is not None:
                return n_samples
    sys.exit("No answer from board. Check that the port is right")

def read_gesture(ser: serial.Serial):
    """wait for one BEGIN ... END block in the serial stream and return it as a list of 6-value rows"""
    rows = None
    while(True):
        line = read_line(ser=ser)
        if not line:
            continue #keep waiting
        if line == "BEGIN":
            rows = []
        elif line == "END":
            if rows is not None:
                return rows
        elif rows is not None:
            parts = line.split(",")
            if len(parts) != len(CHANNELS):
                rows = None #something strange with recording, drop this one
                continue
            rows.append([float(x) for x in parts])

def open_output(path, n_samples):
    """open the csv for appending. writes the header for a new file and returns the next sample_id"""
    header = META + [f"{c}{t}" for t in range(n_samples) for c in CHANNELS]
    next_id = 1
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.reader(f)
            existing = next(reader, None)
            if existing != header:
                sys.exit(f"{path} was recorded with different settings. use another --session.")
            next_id = sum(1 for _ in reader) + 1
        f = open(path, "a", newline="")
    else:
        f = open(path, "w", newline="")
        csv.writer(f).writerow(header)
    return f, next_id

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.session}_{args.person}_board{args.board}.csv")

    ser = serial.Serial(args.port, 115200, timeout=1)
    n_samples = get_settings(ser=ser)
    f, sample_id = open_output(path=path, n_samples=n_samples)
    writer = csv.writer(f)

    print(f"\nSaving to {path}")
    print(f"Recording '{args.label}'. Hold board still then do the gesture. Ctrl+c to stop \n")

    kept = 0
    try:
        while args.count is None or kept < args.count:
            rows = read_gesture(ser)
            if len(rows) != n_samples:
                print(f"Got {len(rows)} samples instead of {n_samples}, gesture discarded")
                continue

            peak = max((r[0] ** 2 + r[1] ** 2 + r[2] ** 2) ** 0.5 for r in rows)
            answer = input(f" gesture recorded (peak {peak:.2f} g). "
                           "Enter = keep, d = discard, q = quit: ").lower().strip()

            if answer == "q":
                break
            if answer == "d":
                print(" discarded")
            else:
                meta = [LABELS[args.label], args.label, args.person, args.board, args.session, sample_id]
                writer.writerow(meta + [f"{v:.3f}" for r in rows for v in r])
                f.flush()
                sample_id += 1
                kept += 1
                print(f" kept ({kept}) this run")
            ser.reset_input_buffer() #ignore stuff recorded during answer
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        ser.close()
    print(f"Recording ended, {kept} recordings saved in {path}")


if __name__ == "__main__":
    main()