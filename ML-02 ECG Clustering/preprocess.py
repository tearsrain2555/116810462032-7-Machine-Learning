# preprocess.py
# Step 2: Prepare data for clustering
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

OUT_DIR = "results"
RAW_FILE = os.path.join(OUT_DIR, "eeg_raw.csv")
FEAT_FILE = os.path.join(OUT_DIR, "eeg_features.csv")

FS = 125.0        # ปรับให้ตรงกับ sampling rate จริงของชุดข้อมูลหากทราบค่าแน่นอน
CUTOFF = 40.0      # low-pass cutoff (Hz)

BANDS = {

}


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS, order=4):
    nyq = 0.5 * fs
    min_len = max(order * 3 + 5, 20)
    if cutoff >= nyq or len(signal) < min_len:
        return signal
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal, fs=FS):
    nperseg = min(256, len(signal))
    if nperseg < 8:
        return {name: 0.0 for name in BANDS}
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    freq_step = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    powers = {}
    for name, (low, high) in BANDS.items():
        idx = (freqs >= low) & (freqs < high)
        powers[name] = float(np.sum(psd[idx]) * freq_step) if np.any(idx) else 0.0
    return powers


def extract_features(signal):
    f = {}
    mean_val = float(np.mean(signal))
    std_val = float(np.std(signal))
    min_val = float(np.min(signal))
    max_val = float(np.max(signal))

    f["mean"] = mean_val
    f["std"] = std_val
    f["min"] = min_val
    f["max"] = max_val
    f["range"] = max_val - min_val
    f["skewness"] = float(skew(signal)) if std_val > 0 else 0.0
    f["kurtosis"] = float(kurtosis(signal)) if std_val > 0 else 0.0
    f["line_length"] = float(np.sum(np.abs(np.diff(signal)))) if len(signal) > 1 else 0.0
    centered = signal - mean_val
    f["zero_cross"] = int(np.sum(np.diff(np.sign(centered)) != 0)) if len(signal) > 1 else 0

    powers = band_power(signal)
    total = sum(powers.values())
    for name, val in powers.items():
        f["log_" + name] = float(np.log10(max(val, 0.0) + 1e-10))
        f["rel_" + name] = float(val / total) if total > 0 else 0.0
    return f


def run_preprocess():
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(
            f"ไม่พบไฟล์ {RAW_FILE} กรุณารัน load_data.py ก่อนเพื่อสร้างไฟล์ข้อมูลดิบ"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    raw = pd.read_csv(RAW_FILE)
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    if not signal_cols:
        raise ValueError("ไม่พบคอลัมน์สัญญาณที่ขึ้นต้นด้วย 'x' ใน results/eeg_raw.csv")

    print("Raw data:", raw.shape)

    # แปลงคอลัมน์สัญญาณให้เป็นตัวเลขทั้งหมดก่อน (ค่าที่แปลงไม่ได้จะกลายเป็น NaN)
    sig_matrix = raw[signal_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    files = raw["file"].astype(str).tolist() if "file" in raw.columns else [f"row_{i}" for i in range(len(raw))]
    labels = raw["label"].astype(str).tolist() if "label" in raw.columns else ["unknown"] * len(raw)

    feature_rows = []
    for i in range(len(raw)):
        sig = sig_matrix[i]
        sig = sig[~np.isnan(sig)]
        if len(sig) == 0:
            sig = np.zeros(32, dtype=float)
        sig_filt = lowpass_filter(sig)
        feats = extract_features(sig_filt)
        feats["file"] = files[i]
        feats["label"] = labels[i]
        feature_rows.append(feats)

    features = pd.DataFrame(feature_rows)
    cols = ["file", "label"] + [c for c in features.columns if c not in ["file", "label"]]
    features = features[cols]

    num_cols = [c for c in features.columns if c not in ["file", "label"]]
    features[num_cols] = features[num_cols].replace([np.inf, -np.inf], np.nan)
    for c in num_cols:
        if features[c].isna().any():
            med = features[c].median()
            features[c] = features[c].fillna(0.0 if pd.isna(med) else med)

    features.to_csv(FEAT_FILE, index=False)
    print("Feature table:", features.shape)
    print("Saved ->", FEAT_FILE)


if __name__ == "__main__":
    run_preprocess()