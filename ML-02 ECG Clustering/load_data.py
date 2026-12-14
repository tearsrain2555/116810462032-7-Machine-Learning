# load_data.py
# Step 1: Download dataset from Kaggle and build results/eeg_raw.csv
# Dataset: samnikolas/eeg-dataset
# Output : results/eeg_raw.csv (1 row = 1 signal segment, columns: file, label, x0..xn)

import os
import re
import kagglehub
import numpy as np
import pandas as pd

DATASET_SLUG = "shayanfazeli/heartbeat"
OUT_DIR = "results"


def download_dataset(slug=DATASET_SLUG):
    path = kagglehub.dataset_download(slug)
    print("Dataset path:", path)
    return path


def list_data_files(root_dir):
    found = []
    for root, _, files in os.walk(root_dir):
        for name in sorted(files):
            if name.lower().endswith(".csv") and "mitbih" in name.lower():
                found.append(os.path.join(root, name))
                
    return found


def extract_label_from_name(filename):
    # ดึงตัวเลขหรือป้ายกำกับจากชื่อไฟล์กรณีที่ไม่ได้แยกไฟล์ label ไว้ต่างหาก
    match = re.search(r"(?:label|class|target|y)[_-]?([A-Za-z0-9]+)", filename, re.IGNORECASE)
    if match:
        return match.group(1)
    return "unknown"


def load_csv_file(path, max_rows=5000):
    # header=None tells pandas the first row is data, not column names
    df = pd.read_csv(path, header=None)

    # Optional: limit rows so K-Means & plots run fast (remove [:max_rows] to use all rows)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    base_name = os.path.basename(path)
    rows = []

    # Columns 0..186 = ECG signal, Column 187 (last column) = label (0, 1, 2, 3, or 4)
    signals = df.iloc[:, :-1].to_numpy(dtype=float)
    labels = df.iloc[:, -1].astype(int).to_numpy()

    for idx, (sig, lbl) in enumerate(zip(signals, labels)):
        rows.append((f"{base_name}#row{idx}", lbl, sig))

    return rows


def load_npy_file(path):
    arr = np.load(path, allow_pickle=True)
    base_name = os.path.basename(path)
    lbl = extract_label_from_name(base_name)
    rows = []

    if arr.ndim == 1:
        rows.append((base_name, lbl, arr.astype(float)))
    elif arr.ndim == 2:
        # สมมติ shape เป็น (n_channels, n_samples) -> 1 แถวต่อ 1 แชนเนล
        for i in range(arr.shape[0]):
            rows.append((f"{base_name}#ch{i}", lbl, arr[i].astype(float)))
    elif arr.ndim == 3:
        # สมมติ shape เป็น (n_trials, n_channels, n_samples)
        for t in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                rows.append((f"{base_name}#t{t}_c{c}", lbl, arr[t, c].astype(float)))
    return rows


def build_raw_dataframe(files):
    all_rows = []
    for path in files:
        lower = path.lower()
        if lower.endswith(".csv"):
            all_rows.extend(load_csv_file(path))
        elif lower.endswith(".npy"):
            all_rows.extend(load_npy_file(path))
        elif lower.endswith(".txt"):
            try:
                sig = np.loadtxt(path).astype(float)
                base_name = os.path.basename(path)
                all_rows.append((base_name, extract_label_from_name(base_name), sig))
            except Exception as exc:
                print(f"Skip {path}: {exc}")

    if not all_rows:
        raise ValueError("ไม่พบข้อมูลสัญญาณที่อ่านได้ กรุณาตรวจสอบโครงสร้างไฟล์ในโฟลเดอร์ที่ดาวน์โหลด")

    # จัดความยาวสัญญาณให้เท่ากันตามความยาวสั้นสุดเพื่อไม่ให้คอลัมน์ x0..xn แหว่ง
    min_len = min(len(item[2]) for item in all_rows)
    signal_cols = ["x" + str(i) for i in range(min_len)]
    columns = ["file", "label"] + signal_cols

    formatted_rows = []
    for fname, lbl, sig in all_rows:
        formatted_rows.append([fname, lbl] + list(sig[:min_len]))

    return pd.DataFrame(formatted_rows, columns=columns)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset_dir = download_dataset()
    files = list_data_files(dataset_dir)
    print(f"Found {len(files)} candidate files:")
    for f in files[:15]:
        print(" -", os.path.relpath(f, dataset_dir))

    df = build_raw_dataframe(files)
    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path, "| shape:", df.shape)