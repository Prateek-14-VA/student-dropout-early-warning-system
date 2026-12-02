import io
import os
import sys
import time
import zipfile
import urllib.request
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CONTEXT_DIR = os.path.join(BASE_DIR, "data", "context")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CONTEXT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip hidden tabs/whitespace from raw UCI dataset headers."""
    df.columns = [col.strip().replace("\t", "") for col in df.columns]
    return df


def fetch_bytes_with_retry(url: str, retries: int = 3) -> bytes:
    """Download raw bytes with a browser User-Agent and retry backoff."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            print(f"  [Attempt {attempt}/{retries}] Connection issue ({e}), retrying...")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download from {url}: {last_err}")


def parse_zip_dataset(raw_bytes: bytes, csv_sep: str = ",") -> pd.DataFrame:
    """Extract CSV or ARFF data inside a UCI ZIP archive into a DataFrame."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        data_files = [n for n in zf.namelist() if n.lower().endswith((".csv", ".arff"))]
        target_file = data_files[0]
        with zf.open(target_file) as f:
            if target_file.lower().endswith(".arff"):
                lines = [line.decode("utf-8", errors="ignore").strip() for line in f.readlines()]
                cols = []
                data_rows = []
                in_data = False
                for line in lines:
                    if not line or line.startswith("%"):
                        continue
                    if line.lower().startswith("@attribute"):
                        parts = line.split()
                        cols.append(parts[1].strip("'\""))
                    elif line.lower().startswith("@data"):
                        in_data = True
                    elif in_data:
                        data_rows.append([val.strip("'\"") for val in line.split(",")])
                return pd.DataFrame(data_rows, columns=cols)
            else:
                return pd.read_csv(f, sep=csv_sep)


def download_uci_697() -> pd.DataFrame:
    """Download UCI #697 (Predict Students' Dropout and Academic Success)."""
    out_path = os.path.join(RAW_DIR, "uci_697_dropout.csv")
    print("\nFetching Primary Training Dataset (UCI #697)...")
    url = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
    raw_bytes = fetch_bytes_with_retry(url)
    df = clean_column_names(parse_zip_dataset(raw_bytes, csv_sep=";"))
    df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} ({df.shape[0]} rows x {df.shape[1]} columns)")
    return df


def download_uci_467() -> pd.DataFrame:
    """Download UCI #467 (Indian Student Academics Performance)."""
    out_path = os.path.join(RAW_DIR, "uci_467_indian_perf.csv")
    print("\nFetching Indian Validation Dataset 1 (UCI #467)...")
    url = "https://archive.ics.uci.edu/static/public/467/student+academics+performance.zip"
    raw_bytes = fetch_bytes_with_retry(url)
    df = clean_column_names(parse_zip_dataset(raw_bytes))
    df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} ({df.shape[0]} rows x {df.shape[1]} columns)")
    return df


def download_assam_entrance() -> pd.DataFrame:
    """Download UCI #582 (Student Performance on an Entrance Examination - Assam, India)."""
    out_path = os.path.join(RAW_DIR, "uci_assam_entrance.csv")
    print("\nFetching Indian Validation Dataset 2 (UCI #582 - Assam Entrance)...")
    url = "https://archive.ics.uci.edu/static/public/582/student+performance+on+an+entrance+examination.zip"
    raw_bytes = fetch_bytes_with_retry(url)
    df = clean_column_names(parse_zip_dataset(raw_bytes))
    df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} ({df.shape[0]} rows x {df.shape[1]} columns)")
    return df


def create_indian_context_dataset() -> pd.DataFrame:
    """Create structured Indian Higher Education & UDISE+ context dataset."""
    context_records = [
        {"State_UT": "All India (National)", "Secondary_Dropout_Rate_Pct": 12.6, "Higher_Ed_GER_Pct": 28.4, "Region": "National"},
        {"State_UT": "Karnataka", "Secondary_Dropout_Rate_Pct": 14.6, "Higher_Ed_GER_Pct": 36.2, "Region": "South"},
        {"State_UT": "Tamil Nadu", "Secondary_Dropout_Rate_Pct": 4.5, "Higher_Ed_GER_Pct": 47.0, "Region": "South"},
        {"State_UT": "Kerala", "Secondary_Dropout_Rate_Pct": 5.5, "Higher_Ed_GER_Pct": 41.3, "Region": "South"},
        {"State_UT": "Andhra Pradesh", "Secondary_Dropout_Rate_Pct": 16.7, "Higher_Ed_GER_Pct": 36.5, "Region": "South"},
        {"State_UT": "Telangana", "Secondary_Dropout_Rate_Pct": 13.7, "Higher_Ed_GER_Pct": 40.0, "Region": "South"},
        {"State_UT": "Maharashtra", "Secondary_Dropout_Rate_Pct": 10.7, "Higher_Ed_GER_Pct": 35.3, "Region": "West"},
        {"State_UT": "Gujarat", "Secondary_Dropout_Rate_Pct": 17.8, "Higher_Ed_GER_Pct": 24.0, "Region": "West"},
        {"State_UT": "Rajasthan", "Secondary_Dropout_Rate_Pct": 7.7, "Higher_Ed_GER_Pct": 28.6, "Region": "North"},
        {"State_UT": "Uttar Pradesh", "Secondary_Dropout_Rate_Pct": 9.7, "Higher_Ed_GER_Pct": 24.1, "Region": "North"},
        {"State_UT": "Bihar", "Secondary_Dropout_Rate_Pct": 20.5, "Higher_Ed_GER_Pct": 17.1, "Region": "East"},
        {"State_UT": "Odisha", "Secondary_Dropout_Rate_Pct": 27.3, "Higher_Ed_GER_Pct": 22.1, "Region": "East"},
        {"State_UT": "West Bengal", "Secondary_Dropout_Rate_Pct": 18.0, "Higher_Ed_GER_Pct": 26.3, "Region": "East"},
        {"State_UT": "Assam", "Secondary_Dropout_Rate_Pct": 20.3, "Higher_Ed_GER_Pct": 16.9, "Region": "North-East"},
        {"State_UT": "Madhya Pradesh", "Secondary_Dropout_Rate_Pct": 10.1, "Higher_Ed_GER_Pct": 28.9, "Region": "Central"},
    ]
    df_context = pd.DataFrame(context_records)
    out_path = os.path.join(CONTEXT_DIR, "india_context_reference.csv")
    df_context.to_csv(out_path, index=False)
    print(f"\n[SAVED] Indian Context Reference Table -> {out_path} ({len(df_context)} rows)")
    return df_context


def inspect_schemas(df_697: pd.DataFrame, df_467: pd.DataFrame, df_assam: pd.DataFrame):
    """Print detailed column names, data types, and target distributions."""
    print("\n" + "=" * 75)
    print("DATASET 1: UCI #697 - Predict Students' Dropout and Academic Success")
    print("=" * 75)
    print("\nTarget Class Distribution:")
    target_counts = df_697["Target"].value_counts()
    target_pcts = df_697["Target"].value_counts(normalize=True) * 100
    for cls in target_counts.index:
        print(f"  - {cls:<10}: {target_counts[cls]:>4} students ({target_pcts[cls]:.2f}%)")

    print("\nAll 36 Feature Columns & Data Types:")
    for idx, (col, dtype) in enumerate(df_697.dtypes.items(), 1):
        if col != "Target":
            print(f"  {idx:>2}. {col:<48} | {str(dtype)}")

    print("\n" + "=" * 75)
    print("DATASET 2: UCI #467 - Indian Student Academics Performance (Validation)")
    print("=" * 75)
    for idx, (col, dtype) in enumerate(df_467.dtypes.items(), 1):
        sample_vals = df_467[col].dropna().unique()[:4].tolist()
        print(f"  {idx:>2}. {col:<25} | {str(dtype):<8} | Sample: {sample_vals}")

    print("\n" + "=" * 75)
    print("DATASET 3: UCI #582 - Assam Entrance Examination (Validation)")
    print("=" * 75)
    for idx, (col, dtype) in enumerate(df_assam.dtypes.items(), 1):
        sample_vals = df_assam[col].dropna().unique()[:4].tolist()
        print(f"  {idx:>2}. {col:<25} | {str(dtype):<8} | Sample: {sample_vals}")


def main():
    print("=" * 75)
    print("PHASE 2: Downloading & Inspecting Synopsis Datasets")
    print("=" * 75)

    df_697 = download_uci_697()
    df_467 = download_uci_467()
    df_assam = download_assam_entrance()
    create_indian_context_dataset()
    inspect_schemas(df_697, df_467, df_assam)
    print("\nPhase 2 Dataset Download & Inspection Completed Successfully!")


if __name__ == "__main__":
    main()
