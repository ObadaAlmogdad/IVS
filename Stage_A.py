"""
===============================================================================
SVU — MSAI | Course: WVS — Intelligent Vision Systems (S26)
Stage A: Dataset Selection, Leak-Free Splits, Team Contract & Documentation
Dataset: EuroSAT (RGB) — 10 LULC classes, 64x64 Sentinel-2 patches
File   : stage_a_eurosat_setup.py
===============================================================================
"""

# %% [Cell 1] Environment Setup, Optional Drive Mount, Fixed Seeds & Summary
# =============================================================================
# Cell 1: Environment Setup, Fixed Random Seeds, and Package/Hardware Summary
# -----------------------------------------------------------------------------
# Usage guide:
#   - Team members (shared Drive):
#       USE_DRIVE = True, ALLOW_CREATE_SPLITS = False,
#       EXPECTED_SPLITS_SHA256 = "<official hash>"
#   - One-time refresh after updating plots/docs (Team Lead only):
#       Set FORCE_REGENERATE_FIGURES = True and FORCE_REGENERATE_DOCS = True,
#       run once, inspect the outputs, then switch both back to False.
#   - Independent reproduction / grader (no shared Drive):
#       USE_DRIVE = False, ALLOW_CREATE_SPLITS = True,
#       EXPECTED_SPLITS_SHA256 = None
# =============================================================================

import os
import sys
import json
import shutil
import random
import hashlib
import zipfile
import platform
import subprocess
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

import torch
import torchvision
import sklearn
import cv2
from sklearn.model_selection import train_test_split

# -------------------------
# Master Control Flags
# -------------------------
SEED = 42
USE_DRIVE = True                   # Set False for standalone / grader runs
ALLOW_CREATE_SPLITS = False        # False = stop if splits.csv is missing on Drive
EXPECTED_TOTAL_IMAGES = 27000      # Expected raw image count in EuroSAT (RGB)

# Shared folder name inside "My Drive" (must match the shortcut name)
SHARED_DRIVE_FOLDER_NAME = "WVS_S26_IVS_EuroSAT"

# Official SHA-256 checksum of splits.csv (set to None only when creating fresh splits)
EXPECTED_SPLITS_SHA256 = "d5b894112f4209113f450a99ec56381de7cf5cf062cfadb6aaef21fc119b4c5e"

# Overwrite protection flags (leave False during normal team runs)
FORCE_REGENERATE_FIGURES = False   # Flip to True once to rebuild fig1 & fig2, then revert
FORCE_REGENERATE_DOCS = False      # Flip to True once to rebuild dataset_docs.txt, then revert
RUN_FULL_AUDIT_ON_LOAD = False     # True = also re-hash all 27k images on load (slower)

# -------------------------
# 1) Fix Random Seeds for Reproducibility
# -------------------------
def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# -------------------------
# 2) Configure Paths (Shared Contract on Drive, Unpacked Data Locally)
# -------------------------
IN_COLAB = Path("/content").exists()

if USE_DRIVE and IN_COLAB:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive") / SHARED_DRIVE_FOLDER_NAME
    # Prevent silently creating an empty folder if a teammate forgot the shortcut
    if not ALLOW_CREATE_SPLITS and not BASE_DIR.exists():
        raise FileNotFoundError(
            f"Shared Drive folder not found at: {BASE_DIR}\n"
            f"Add a shortcut of '{SHARED_DRIVE_FOLDER_NAME}' to 'My Drive' "
            "or update SHARED_DRIVE_FOLDER_NAME."
        )
    DATA_DIR = Path("/content/data")  # Always keep unpacked images on fast local disk
else:
    if USE_DRIVE and not IN_COLAB:
        print("[INFO] Not running inside Colab; falling back to local project folder.")
    BASE_DIR = Path("/content/wvs_ivs_project") if IN_COLAB else Path("./wvs_ivs_project")
    DATA_DIR = BASE_DIR / "local_data"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
SHARED_DATA_DIR = BASE_DIR / "data"  # Holds a single shared copy of EuroSAT_RGB.zip

if not ALLOW_CREATE_SPLITS and USE_DRIVE and IN_COLAB:
    # Ensure existing shared directories are present without masking missing contracts
    if not ARTIFACTS_DIR.exists():
        raise FileNotFoundError(
            f"Expected artifacts folder not found at: {ARTIFACTS_DIR}\n"
            "Verify that you mounted the right Google account and shared folder shortcut."
        )
else:
    for d in [BASE_DIR, DATA_DIR, ARTIFACTS_DIR, SHARED_DATA_DIR]:
        d.mkdir(parents=True, exist_ok=True)

DATA_DIR.mkdir(parents=True, exist_ok=True)
SHARED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Create isolated subfolders per task/member to avoid accidental overwrites
SUBFOLDERS = ["preprocessing", "pca", "svm", "cnn_custom", "cnn_transfer", "error_analysis"]
for sf in SUBFOLDERS:
    (ARTIFACTS_DIR / sf).mkdir(parents=True, exist_ok=True)

print(f"BASE_DIR      : {BASE_DIR}")
print(f"DATA_DIR      : {DATA_DIR}  (local fast storage)")
print(f"ARTIFACTS_DIR : {ARTIFACTS_DIR}")

# -------------------------
# 3) Environment & Package Summary (Required for Attachment 2)
# -------------------------
def get_ram_gb():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if "MemTotal" in line:
                    return round(int(line.split()[1]) / (1024 ** 2), 2)
    except Exception:
        return "Unknown"
    return "Unknown"

device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
env_info = {
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    "python_version": sys.version.split()[0],
    "os_platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "ram_total_gb": get_ram_gb(),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "gpu_name": device_name,
    "random_seed": SEED,
    "use_drive": USE_DRIVE,
    "allow_create_splits": ALLOW_CREATE_SPLITS,
    "packages": {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "opencv-python": cv2.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "seaborn": sns.__version__,
    },
}

print("\n" + "=" * 65)
print("ENVIRONMENT & PACKAGE SUMMARY")
print("=" * 65)
print(json.dumps(env_info, indent=2))

env_json_path = ARTIFACTS_DIR / "environment_summary.json"
if not env_json_path.exists() or not USE_DRIVE:
    with open(env_json_path, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)
    print(f"Saved environment summary to: {env_json_path}")


# %% [Cell 2] Fetch EuroSAT (RGB), Verify Checksums & Extract Locally
# =============================================================================
# Cell 2: Download or Copy Official EuroSAT (RGB) Archive & Verify Checksums
# -----------------------------------------------------------------------------
# Retrieval priority:
#   1) Reuse local archive if present and MD5 matches Zenodo.
#   2) Otherwise, copy master archive from shared Drive (fast, offline-friendly).
#   3) Otherwise, download directly from Zenodo (works for standalone/grader runs).
#   4) When USE_DRIVE=True, store one master copy in Drive/data if missing.
# =============================================================================

DATASET_NAME = "EuroSAT (RGB)"
ZENODO_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EXPECTED_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"  # Official Zenodo MD5 checksum

ZIP_LOCAL = DATA_DIR / "EuroSAT_RGB.zip"
ZIP_SHARED = SHARED_DATA_DIR / "EuroSAT_RGB.zip"
EXTRACT_DIR = DATA_DIR / "eurosat_rgb_extracted"

def compute_file_hash(filepath: Path, algo: str = "sha256", chunk_size: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url: str, dst: Path):
    if shutil.which("wget"):
        subprocess.run(["wget", "-q", "--show-progress", "-O", str(dst), url], check=True)
    else:
        print("wget not found; downloading via urllib...")
        urllib.request.urlretrieve(url, str(dst))

# 1) Ensure a valid local archive exists before extraction
need_fetch = True
if ZIP_LOCAL.exists():
    print(f"Found local archive: {ZIP_LOCAL}. Verifying MD5...")
    if compute_file_hash(ZIP_LOCAL, "md5") == EXPECTED_MD5:
        print("Local archive MD5 PASSED.")
        need_fetch = False
    else:
        print("[WARNING] Local archive MD5 mismatch (incomplete/corrupted). Re-fetching...")
        ZIP_LOCAL.unlink(missing_ok=True)

if need_fetch:
    if USE_DRIVE and ZIP_SHARED.exists():
        print(f"Copying archive from shared Drive ({ZIP_SHARED}) to local disk...")
        shutil.copy2(ZIP_SHARED, ZIP_LOCAL)
    else:
        print(f"Downloading {DATASET_NAME} from Zenodo...")
        download_file(ZENODO_URL, ZIP_LOCAL)

# 2) Verify final MD5, compute SHA-256, and report archive size
archive_size_mb = ZIP_LOCAL.stat().st_size / (1024 * 1024)
actual_md5 = compute_file_hash(ZIP_LOCAL, "md5")
actual_sha256 = compute_file_hash(ZIP_LOCAL, "sha256")

print("\n" + "=" * 65)
print("ARCHIVE INTEGRITY CHECK")
print("=" * 65)
print(f"Archive size : {archive_size_mb:.2f} MB")
print(f"MD5          : {actual_md5}")
print(f"Expected MD5 : {EXPECTED_MD5}")
print(f"SHA-256      : {actual_sha256}")
assert actual_md5 == EXPECTED_MD5, "MD5 mismatch! Archive is corrupted."
print("Archive checksum check PASSED.")

# Save a single master copy to shared Drive if it does not exist yet
if USE_DRIVE and not ZIP_SHARED.exists():
    print(f"\nSaving master archive copy to shared Drive: {ZIP_SHARED}")
    shutil.copy2(ZIP_LOCAL, ZIP_SHARED)
    print("Master archive saved to shared Drive.")

# 3) Extract archive onto fast local disk (never extract 27k JPEGs onto Drive FUSE)
def find_class_root(root: Path) -> Path:
    for p in [root, *root.rglob("*")]:
        if p.is_dir():
            subdirs = [d for d in p.iterdir() if d.is_dir()]
            if len(subdirs) == 10 and (p / "AnnualCrop").is_dir():
                return p
    raise FileNotFoundError(f"Could not locate EuroSAT 10-class directory inside {root}!")

if not EXTRACT_DIR.exists():
    print(f"\nExtracting archive locally to {EXTRACT_DIR}...")
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_LOCAL, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("Extraction complete.")
else:
    print(f"\nExtracted directory already exists locally: {EXTRACT_DIR}")

CLASS_ROOT = find_class_root(EXTRACT_DIR)
CLASS_NAMES = sorted([d.name for d in CLASS_ROOT.iterdir() if d.is_dir()])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

print(f"Detected class root : {CLASS_ROOT}")
print(f"Classes ({len(CLASS_NAMES)})      : {CLASS_NAMES}")


# %% [Cell 3] Integrity Audit & Leak-Free Stratified Splits (Contract Safeguard)
# =============================================================================
# Cell 3: Image Count Check, Corruption Verification & Stratified 70/15/15 Split
# -----------------------------------------------------------------------------
# Single-source-of-truth contract logic:
#   - If splits.csv exists: load it, verify SHA-256, verify zero leakage,
#     confirm exact 27,000 raw image count, and run real PIL corruption checks.
#   - If splits.csv is missing:
#       * When ALLOW_CREATE_SPLITS=False -> STOP immediately (never invent a new split!).
#       * When ALLOW_CREATE_SPLITS=True  -> run full audit, deduplicate, split 70/15/15,
#         verify zero leakage, and export portable splits.csv (no abs_path).
# =============================================================================

SPLITS_CSV = ARTIFACTS_DIR / "splits.csv"
SPLIT_DIST_CSV = ARTIFACTS_DIR / "split_class_distribution.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9

def list_all_image_paths(class_root: Path, class_names: list) -> list:
    return sorted(
        [
            p
            for cls in class_names
            for p in (class_root / cls).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )

def verify_images_integrity(image_paths: list) -> list:
    """Actually open and verify every image file with Pillow (catches corrupted files)."""
    corrupted = []
    for img_path in tqdm(image_paths, desc="Verifying image integrity"):
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as e:
            corrupted.append((str(img_path), str(e)))
    return corrupted

def verify_zero_leakage(df_check: pd.DataFrame):
    tr = df_check[df_check["split"] == "train"]
    va = df_check[df_check["split"] == "val"]
    te = df_check[df_check["split"] == "test"]

    id_ov = (
        len(set(tr["image_id"]) & set(va["image_id"])),
        len(set(tr["image_id"]) & set(te["image_id"])),
        len(set(va["image_id"]) & set(te["image_id"])),
    )
    path_ov = (
        len(set(tr["rel_path"]) & set(va["rel_path"])),
        len(set(tr["rel_path"]) & set(te["rel_path"])),
        len(set(va["rel_path"]) & set(te["rel_path"])),
    )
    hash_ov = (
        len(set(tr["sha256"]) & set(va["sha256"])),
        len(set(tr["sha256"]) & set(te["sha256"])),
        len(set(va["sha256"]) & set(te["sha256"])),
    )

    assert sum(id_ov) == 0, f"Index leakage detected: {id_ov}"
    assert sum(path_ov) == 0, f"Path leakage detected: {path_ov}"
    assert sum(hash_ov) == 0, f"SHA-256 content leakage detected: {hash_ov}"
    assert (df_check["split"] == "unassigned").sum() == 0, "Unassigned samples exist!"
    return id_ov, path_ov, hash_ov

def run_full_image_audit(image_paths: list, class_root: Path, class_to_idx: dict):
    """Full audit: verifies integrity, resolution, color mode, and SHA-256 hash."""
    records = []
    corrupted = []
    for idx, img_path in enumerate(tqdm(image_paths, desc="Auditing images (integrity + SHA-256)")):
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                mode = img.mode
                img.verify()
            img_sha256 = compute_file_hash(img_path, "sha256", chunk_size=65536)
            cls_name = img_path.parent.name
            records.append({
                "image_id": idx,
                "rel_path": img_path.relative_to(class_root).as_posix(),  # Portable POSIX path
                "class_name": cls_name,
                "label": class_to_idx[cls_name],
                "width": width,
                "height": height,
                "mode": mode,
                "sha256": img_sha256,
            })
        except Exception as e:
            corrupted.append((str(img_path), str(e)))
    return pd.DataFrame(records), corrupted

# Always count raw extracted images and verify all 27,000 files are present
all_raw_paths = list_all_image_paths(CLASS_ROOT, CLASS_NAMES)
n_raw_images = len(all_raw_paths)
print(f"\nRaw images found on disk: {n_raw_images} (expected: {EXPECTED_TOTAL_IMAGES})")
assert n_raw_images == EXPECTED_TOTAL_IMAGES, (
    f"Incomplete dataset! Found {n_raw_images} images, expected exactly {EXPECTED_TOTAL_IMAGES}."
)

# ---------------------------------------------------------
# Branch A: Create a brand-new splits.csv (only when explicitly allowed)
# ---------------------------------------------------------
if not SPLITS_CSV.exists():
    if not ALLOW_CREATE_SPLITS:
        raise FileNotFoundError(
            f"STOPPED: Official split manifest not found at: {SPLITS_CSV}\n"
            "ALLOW_CREATE_SPLITS is False to prevent creating an unauthorized split.\n"
            "Check your Google Drive shortcut/account, or set ALLOW_CREATE_SPLITS = True "
            "only if you intend to recreate splits independently."
        )

    print("\n[MODE: CREATE CONTRACT] splits.csv not found and ALLOW_CREATE_SPLITS=True.")
    df_raw, corrupted_files = run_full_image_audit(all_raw_paths, CLASS_ROOT, CLASS_TO_IDX)
    n_corrupted = len(corrupted_files)

    print("\n" + "=" * 65)
    print("DATASET AUDIT SUMMARY")
    print("=" * 65)
    print(f"Total raw images     : {n_raw_images}")
    print(f"Valid readable images: {len(df_raw)}")
    print(f"Corrupted images     : {n_corrupted}")
    if n_corrupted > 0:
        print(f"Sample corrupted     : {corrupted_files[:5]}")
        raise RuntimeError(f"Found {n_corrupted} corrupted image(s). Inspect before splitting.")
    print(f"Unique resolutions   : {df_raw[['width', 'height']].drop_duplicates().values.tolist()}")
    print(f"Unique color modes   : {df_raw['mode'].unique().tolist()}")

    # Remove exact SHA-256 duplicates before splitting to prevent content leakage
    n_exact_dups = int(df_raw["sha256"].duplicated().sum())
    if n_exact_dups > 0:
        label_conflicts = df_raw.groupby("sha256")["class_name"].nunique()
        n_conflicts = int((label_conflicts > 1).sum())
        print(f"Exact duplicate hash : {n_exact_dups} duplicate rows (label conflicts: {n_conflicts})")
        df_clean = df_raw.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
        df_clean["image_id"] = np.arange(len(df_clean))
        print(f"Size after dedup     : {len(df_clean)}")
    else:
        print("Exact duplicate hash : 0 (no exact duplicates found)")
        df_clean = df_raw.reset_index(drop=True).copy()

    # Two-stage stratified split: 70% Train / 15% Validation / 15% Test
    train_idx, temp_idx = train_test_split(
        df_clean.index,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df_clean["label"],
        random_state=SEED,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=df_clean.loc[temp_idx, "label"],
        random_state=SEED,
    )

    df_clean["split"] = "unassigned"
    df_clean.loc[train_idx, "split"] = "train"
    df_clean.loc[val_idx, "split"] = "val"
    df_clean.loc[test_idx, "split"] = "test"

    # Strict zero-leakage check before exporting
    id_ov, path_ov, hash_ov = verify_zero_leakage(df_clean)

    # Export portable contract without abs_path and with POSIX '/' separators
    export_cols = ["image_id", "rel_path", "class_name", "label", "width", "height", "mode", "sha256", "split"]
    df_export = df_clean[export_cols].copy()
    df_export["rel_path"] = df_export["rel_path"].str.replace("\\", "/", regex=False)
    df_export.to_csv(SPLITS_CSV, index=False)

    splits_csv_sha256 = compute_file_hash(SPLITS_CSV, "sha256")
    print(f"\nSaved portable splits manifest (no abs_path): {SPLITS_CSV}")
    print("OFFICIAL splits.csv SHA-256 (copy this to EXPECTED_SPLITS_SHA256 for teammates):")
    print(f"  >>> {splits_csv_sha256} <<<")

# ---------------------------------------------------------
# Branch B: Load and verify the existing team contract
# ---------------------------------------------------------
else:
    print(f"\n[MODE: LOAD CONTRACT] Loading existing manifest: {SPLITS_CSV}")
    splits_csv_sha256 = compute_file_hash(SPLITS_CSV, "sha256")
    print(f"splits.csv SHA-256 : {splits_csv_sha256}")

    if EXPECTED_SPLITS_SHA256 is not None:
        assert splits_csv_sha256 == EXPECTED_SPLITS_SHA256, (
            f"SPLITS MANIFEST ALTERED!\n"
            f"  Expected: {EXPECTED_SPLITS_SHA256}\n"
            f"  Actual  : {splits_csv_sha256}"
        )
        print("Contract SHA-256 verification PASSED.")
    else:
        print("[NOTE] EXPECTED_SPLITS_SHA256 is None; paste the official hash for strict verification.")

    df_clean = pd.read_csv(SPLITS_CSV)
    if "abs_path" in df_clean.columns:
        df_clean = df_clean.drop(columns=["abs_path"])

    # Verify zero leakage across loaded splits
    id_ov, path_ov, hash_ov = verify_zero_leakage(df_clean)

    # Always run genuine image corruption verification (never hardcode n_corrupted = 0)
    if RUN_FULL_AUDIT_ON_LOAD:
        df_raw, corrupted_files = run_full_image_audit(all_raw_paths, CLASS_ROOT, CLASS_TO_IDX)
        n_corrupted = len(corrupted_files)
        n_exact_dups = int(df_raw["sha256"].duplicated().sum())
    else:
        corrupted_files = verify_images_integrity(all_raw_paths)
        n_corrupted = len(corrupted_files)
        n_exact_dups = n_raw_images - len(df_clean)

    print(f"Verified image corruption count: {n_corrupted} / {n_raw_images} checked")
    if n_corrupted > 0:
        print(f"Sample corrupted files: {corrupted_files[:5]}")
        raise RuntimeError(f"Found {n_corrupted} corrupted image(s) on local disk!")

# Reconstruct local abs_path in memory only (never written back to splits.csv)
df_clean["abs_path"] = df_clean["rel_path"].apply(lambda r: str(CLASS_ROOT / r))

# Confirm every path referenced by splits.csv exists locally
missing_files = [p for p in df_clean["abs_path"] if not os.path.exists(p)]
assert len(missing_files) == 0, f"Missing {len(missing_files)} image files locally! Sample: {missing_files[:3]}"

train_df = df_clean[df_clean["split"] == "train"].reset_index(drop=True)
val_df   = df_clean[df_clean["split"] == "val"].reset_index(drop=True)
test_df  = df_clean[df_clean["split"] == "test"].reset_index(drop=True)

# Per-class distribution table across splits
split_table = pd.crosstab(df_clean["class_name"], df_clean["split"])[["train", "val", "test"]]
split_table["total"] = split_table.sum(axis=1)
split_table["train_%"] = (split_table["train"] / split_table["total"] * 100).round(2)

if FORCE_REGENERATE_DOCS or not SPLIT_DIST_CSV.exists():
    split_table.to_csv(SPLIT_DIST_CSV)

print("\n" + "=" * 65)
print("ZERO-LEAKAGE AUDIT PASSED (ALL INTERSECTIONS = 0)")
print("=" * 65)
print(
    f"Split sizes -> Train: {len(train_df)} ({len(train_df)/len(df_clean):.2%}) | "
    f"Val: {len(val_df)} ({len(val_df)/len(df_clean):.2%}) | "
    f"Test: {len(test_df)} ({len(test_df)/len(df_clean):.2%})"
)
print(f"Index overlaps  (T∩V, T∩Te, V∩Te): {id_ov}")
print(f"Path overlaps   (T∩V, T∩Te, V∩Te): {path_ov}")
print(f"SHA256 overlaps (T∩V, T∩Te, V∩Te): {hash_ov}")
print(f"Corrupted images verified        : {n_corrupted}")
print("\nPer-class split distribution:")
print(split_table)


# %% [Cell 4] Export High-Resolution Visual Artifacts (IEEE-Ready Figures)
# =============================================================================
# Cell 4: Representative Training Sample Grid & Class Distribution Stacked Bar
# -----------------------------------------------------------------------------
# Note: The legend in fig2 is placed OUTSIDE the axes (centered above the bars,
# below the title) so it never overlaps "River" or "SeaLake".
# =============================================================================

sample_grid_path = ARTIFACTS_DIR / "fig1_eurosat_sample_grid.png"
dist_fig_path = ARTIFACTS_DIR / "fig2_eurosat_class_distribution.png"

# 1) Representative sample grid (10 classes x 5 images sampled from train_df only)
if FORCE_REGENERATE_FIGURES or not sample_grid_path.exists():
    rng = np.random.default_rng(SEED)
    n_cols = 5
    n_rows = len(CLASS_NAMES)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.5, 16))
    for row_idx, cls_name in enumerate(CLASS_NAMES):
        cls_paths = train_df[train_df["class_name"] == cls_name]["abs_path"].values
        chosen = rng.choice(cls_paths, size=n_cols, replace=False)
        for col_idx, p in enumerate(chosen):
            ax = axes[row_idx, col_idx]
            with Image.open(p) as im:
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(
                    cls_name,
                    fontsize=9.5,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=8,
                )

    fig.suptitle(
        "EuroSAT (RGB) — Representative Training Samples (64×64 Sentinel-2 Patches)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.18, 0.0, 1.0, 0.985])
    fig.savefig(sample_grid_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {sample_grid_path}")
else:
    print(f"Skipped (already exists): {sample_grid_path}")

# 2) Stacked bar chart of class distribution (legend cleanly OUTSIDE the plot area)
if FORCE_REGENERATE_FIGURES or not dist_fig_path.exists():
    fig, ax = plt.subplots(figsize=(11, 5.8))
    plot_df = split_table[["train", "val", "test"]]
    plot_df.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#1f77b4", "#ff7f0e", "#2ca02c"],
        edgecolor="white",
        linewidth=0.6,
        width=0.72,
    )

    for idx, total in enumerate(split_table["total"]):
        ax.text(idx, total + 60, str(total), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title(
        "EuroSAT (RGB) Class Distribution Across Leak-Free Stratified Splits (70/15/15)",
        fontsize=12,
        fontweight="bold",
        pad=34,
    )
    ax.set_xlabel("Land-Use / Land-Cover Class", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, split_table["total"].max() * 1.12)

    # Legend placed outside above the bars (no overlap with River / SeaLake)
    ax.legend(
        labels=["Train (70%)", "Validation (15%)", "Test (15%)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    plt.xticks(rotation=30, ha="right", fontsize=9.5)
    plt.tight_layout()

    fig.savefig(dist_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {dist_fig_path}")
else:
    print(f"Skipped (already exists): {dist_fig_path}")


# %% [Cell 5] Generate dataset_docs.txt (Attachment 3)
# =============================================================================
# Cell 5: Generate Dataset & Split Documentation (Attachment 3 — dataset_docs.txt)
# =============================================================================

docs_path = ARTIFACTS_DIR / "dataset_docs.txt"

if FORCE_REGENERATE_DOCS or not docs_path.exists():
    docs_content = f"""====================================================================
DATASET AND SPLIT DOCUMENTATION (Attachment 3 — dataset_docs.txt)
Course: WVS — Intelligent Vision Systems (S26), SVU MSAI
====================================================================

1. DATASET OVERVIEW
-------------------
Name            : EuroSAT (RGB version)
Domain          : Satellite / Remote Sensing (Land Use and Land Cover - LULC)
Sensor Source   : Copernicus Sentinel-2 (optical bands R, G, B resampled to 10 m GSD)
Image Specs     : 64 x 64 pixels, 3 channels (RGB), JPEG format
Total Raw Images: {n_raw_images} (asserted == {EXPECTED_TOTAL_IMAGES})
Duplicates Rmvd : {n_exact_dups} (exact SHA-256 content deduplication)
Final Images    : {len(df_clean)}
Corrupted Files : {n_corrupted} (verified via PIL Image.verify() across all raw files)
Num Classes     : {len(CLASS_NAMES)}
Classes         : {', '.join(CLASS_NAMES)}

2. SOURCE, RETRIEVAL, AND LICENSE
---------------------------------
Official Repo   : https://github.com/phelber/EuroSAT
Zenodo Record   : https://zenodo.org/records/7711810 (DOI: 10.5281/zenodo.7711810)
Direct Download : {ZENODO_URL}
Retrieval Cmd   : wget -O EuroSAT_RGB.zip "{ZENODO_URL}"
License Terms   : MIT License (EuroSAT dataset wrapper); underlying Sentinel-2 data
                  is free and open under the Copernicus Sentinel Data Terms and Conditions.
Primary Citation: P. Helber, B. Bischke, A. Dengel, and D. Borth, "EuroSAT: A Novel
                  Dataset and Deep Learning Benchmark for Land Use and Land Cover
                  Classification," IEEE J. Sel. Top. Appl. Earth Obs. Remote Sens.,
                  vol. 12, no. 7, pp. 2217-2226, 2019, doi: 10.1109/JSTARS.2019.2918242.

3. CHECKSUMS (INTEGRITY & REPRODUCIBILITY)
------------------------------------------
EuroSAT_RGB.zip Size    : {archive_size_mb:.2f} MB
EuroSAT_RGB.zip MD5     : {actual_md5} (matches official Zenodo MD5: {EXPECTED_MD5})
EuroSAT_RGB.zip SHA-256 : {actual_sha256}
splits.csv SHA-256      : {splits_csv_sha256}
splits.csv Format       : Portable (rel_path POSIX '/', NO abs_path stored)

4. SPLIT PROTOCOL & LEAKAGE VERIFICATION
----------------------------------------
Strategy        : Stratified 70% Train / 15% Validation / 15% Test (two-stage sklearn split)
Random Seed     : {SEED}
Train Size      : {len(train_df)} ({len(train_df)/len(df_clean):.2%})
Validation Size : {len(val_df)} ({len(val_df)/len(df_clean):.2%})
Test Size       : {len(test_df)} ({len(test_df)/len(df_clean):.2%})
Leakage Checks  : Train∩Val=0, Train∩Test=0, Val∩Test=0 (verified by index, path, and SHA-256)

Per-Class Split Counts:
{split_table.to_string()}

5. KNOWN COLLECTION BIASES & LIMITATIONS
----------------------------------------
- Geographic Bias: Samples are collected exclusively across European cities/regions
  from Sentinel-2 tiles; generalization to arid, tropical, or Middle Eastern terrain
  is not guaranteed without domain adaptation.
- Spectral Limitation: The RGB subset discards 10 non-visible Sentinel-2 bands (e.g., NIR,
  SWIR) that strongly help separate vegetation subclasses and built-up areas.
- Class Imbalance: Mild imbalance exists (Pasture has 2,000 raw patches vs. 3,000 for
  five other classes). Both Macro-F1 and Weighted-F1 must be reported.
- Spatial Autocorrelation Note: The JPEG RGB archive does not retain GeoTIFF
  coordinates; therefore, exact content deduplication prevents identical-patch leakage,
  while potential proximity of adjacent Sentinel-2 tiles is disclosed as a limitation.

6. EXACT REPRODUCTION INSTRUCTIONS
----------------------------------
- For team members (shared Google Drive folder):
  1. Add a shortcut of '{SHARED_DRIVE_FOLDER_NAME}' from "Shared with me" to "My Drive".
  2. Set USE_DRIVE = True, ALLOW_CREATE_SPLITS = False, and
     EXPECTED_SPLITS_SHA256 = "{splits_csv_sha256}".
  3. Keep FORCE_REGENERATE_FIGURES = False and FORCE_REGENERATE_DOCS = False.
  4. Run Cells 1-3: copies EuroSAT_RGB.zip locally, extracts locally, verifies all
     27,000 images (count + integrity), and validates the splits.csv contract.
- For independent reproduction / grader (without shared Drive):
  1. Set USE_DRIVE = False, ALLOW_CREATE_SPLITS = True, and EXPECTED_SPLITS_SHA256 = None.
  2. Run Cells 1-5: downloads EuroSAT_RGB.zip from Zenodo, verifies MD5/SHA-256,
     audits all 27,000 images, recreates stratified 70/15/15 splits with SEED={SEED},
     and exports all figures and documentation.
"""
    docs_path.write_text(docs_content, encoding="utf-8")
    print(f"Saved documentation to: {docs_path}")
else:
    print(f"Skipped (already exists): {docs_path}")

print("\n" + "=" * 65)
print("STAGE A COMPLETE — READY FOR STAGE B (PREPROCESSING & ABLATION)")
print("=" * 65)
print(f"Loaded DataFrames -> train_df: {len(train_df)} | val_df: {len(val_df)} | test_df: {len(test_df)}")
print(f"Official splits.csv SHA-256: {splits_csv_sha256}")