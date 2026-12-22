"""
===============================================================================
SVU — MSAI | Course: WVS — Intelligent Vision Systems (S26)
Stage A: Dataset Selection, Leak-Free Splits, Team Contract & Documentation
Dataset: EuroSAT (RGB) — 10 LULC classes, 64x64 Sentinel-2 patches
File   : stage_a_eurosat_setup.py  (جاهز للتشغيل كملف واحد أو نسخ كل خلية إلى Colab)
===============================================================================
"""

# %% [Cell 1] إعداد البيئة، ربط Drive الاختياري، تثبيت البذور، وملخص النظام
# =============================================================================
# الخلية 1: إعداد البيئة، البذور العشوائية (Fixed Seeds)، وملخص النظام والمكتبات
# -----------------------------------------------------------------------------
# ملاحظة للفريق:
#   - اضبط USE_DRIVE = True لاستخدام المجلد المشترك (بعد إضافة اختصاره إلى My Drive).
#   - اضبط USE_DRIVE = False عند تشغيل الدفتر خارج Drive الفريق (مثل بيئة المصحّح).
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
# إعدادات التحكم الرئيسية
# -------------------------
SEED = 42
USE_DRIVE = True  # غيّرها إلى False للتشغيل المحلي / بيئة المصحّح

# اسم المجلد المشترك داخل My Drive (يجب أن يطابق اسم الاختصار عند جميع الأعضاء)
SHARED_DRIVE_FOLDER_NAME = "WVS_S26_IVS_EuroSAT"

# (اختياري للزملاء) الصق هنا بصمة SHA-256 الرسمية لملف splits.csv من dataset_docs.txt
# اتركها None عند أول تشغيل (قائد الفريق أو المصحّح)
# EXPECTED_SPLITS_SHA256 = None
EXPECTED_SPLITS_SHA256 = "d5b894112f4209113f450a99ec56381de7cf5cf062cfadb6aaef21fc119b4c5e"
# إعدادات الحماية من الكتابة الفوقية على المجلد المشترك
FORCE_REGENERATE_FIGURES = False   # اتركها False كي لا يكتب الزملاء فوق الرسوم الرسمية
FORCE_REGENERATE_DOCS = False      # اتركها False كي لا يكتب الزملاء فوق dataset_docs.txt
RUN_FULL_AUDIT_ON_LOAD = False     # False = إقلاع سريع للزملاء عند وجود splits.csv معتمد

# -------------------------
# 1) تثبيت البذور العشوائية لضمان إعادة الإنتاج (Reproducibility)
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
# 2) إعداد المسارات (العقد المشترك على Drive، والبيانات محلياً لسرعة القراءة)
# -------------------------
IN_COLAB = Path("/content").exists()

if USE_DRIVE and IN_COLAB:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive") / SHARED_DRIVE_FOLDER_NAME
    DATA_DIR = Path("/content/data")  # البيانات المفكوكة دائماً محلياً على قرص Colab
else:
    if USE_DRIVE and not IN_COLAB:
        print("[INFO] Not running inside Colab; falling back to local project folder.")
    BASE_DIR = Path("/content/wvs_ivs_project") if IN_COLAB else Path("./wvs_ivs_project")
    DATA_DIR = BASE_DIR / "local_data"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
SHARED_DATA_DIR = BASE_DIR / "data"  # لتخزين نسخة واحدة فقط من EuroSAT_RGB.zip على Drive

for d in [BASE_DIR, DATA_DIR, ARTIFACTS_DIR, SHARED_DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# (اختياري) إنشاء مجلدات فرعية لمنع تعارض ملفات الأعضاء داخل artifacts/
SUBFOLDERS = ["preprocessing", "pca", "svm", "cnn_custom", "cnn_transfer", "error_analysis"]
for sf in SUBFOLDERS:
    (ARTIFACTS_DIR / sf).mkdir(parents=True, exist_ok=True)

print(f"BASE_DIR      : {BASE_DIR}")
print(f"DATA_DIR      : {DATA_DIR}  (local fast storage)")
print(f"ARTIFACTS_DIR : {ARTIFACTS_DIR}")

# -------------------------
# 3) ملخص البيئة والمكتبات (مطلوب في Attachment 2)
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


# %% [Cell 2] جلب EuroSAT (RGB) والتحقق من Checksums وفك الضغط محلياً
# =============================================================================
# الخلية 2: تحميل أو نسخ الأرشيف الرسمي EuroSAT (RGB) + التحقق من MD5 وSHA-256
# -----------------------------------------------------------------------------
# منطق الجلب الذكي:
#   1) إن كان الأرشيف موجوداً محلياً وسليماً (MD5 مطابق) -> يُستخدم مباشرة.
#   2) وإلا، إن وُجدت نسخة في Drive المشترك -> تُنسخ محلياً (أسرع ولا تستهلك إنترنت خارجي).
#   3) وإلا -> يُحمَّل مباشرة من Zenodo (بديل موثوق يعمل عند الجميع بما فيهم المصحّح).
#   4) عند وجود USE_DRIVE=True، تُحفَظ نسخة واحدة في Drive/data للزملاء إن لم تكن موجودة.
# =============================================================================

DATASET_NAME = "EuroSAT (RGB)"
ZENODO_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EXPECTED_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"  # البصمة الرسمية على Zenodo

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

# 1) التأكد من وجود الأرشيف المحلي وسلامته قبل فك الضغط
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

# 2) التحقق النهائي من MD5 وحساب SHA-256 وحجم الملف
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

# حفظ نسخة واحدة فقط في Drive المشترك لمشاركة الفريق (عند أول تشغيل)
if USE_DRIVE and not ZIP_SHARED.exists():
    print(f"\nSaving master archive copy to shared Drive: {ZIP_SHARED}")
    shutil.copy2(ZIP_LOCAL, ZIP_SHARED)
    print("Master archive saved to shared Drive.")

# 3) فك الضغط محلياً (وليس على Drive!)
def find_class_root(root: Path) -> Path:
    candidates = [root, *root.rglob("*")]
    for p in candidates:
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


# %% [Cell 3] عقد التقسيم الطبقي الخالي من التسريب (إنشاء مرة واحدة أو تحميل وتحقق)
# =============================================================================
# الخلية 3: فحص البيانات + التقسيم الطبقي (70/15/15) + اختبارات عدم التسريب
# -----------------------------------------------------------------------------
# منطق العقد المشترك (Single Source of Truth):
#   - إن لم يوجد splits.csv بعد: ينشئه (قائد الفريق أو المصحّح)، يفحص كل الصور،
#     يزيل التكرار المطابق SHA-256، يقسّم 70/15/15، ويحفظه بدون abs_path.
#   - إن كان splits.csv موجوداً: يحمّله (الزملاء)، يتحقق من بصمته SHA-256،
#     ويعيد بناء abs_path في الذاكرة فقط دون تعديل الملف المحفوظ أبداً.
# =============================================================================

SPLITS_CSV = ARTIFACTS_DIR / "splits.csv"
SPLIT_DIST_CSV = ARTIFACTS_DIR / "split_class_distribution.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9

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

def run_full_image_audit(class_root: Path, class_names: list, class_to_idx: dict):
    image_paths = sorted(
        [
            p
            for cls in class_names
            for p in (class_root / cls).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )
    records = []
    corrupted = []
    for idx, img_path in enumerate(tqdm(image_paths, desc="Auditing images")):
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                mode = img.mode
                img.verify()  # كشف الملفات التالفة
            img_sha256 = compute_file_hash(img_path, "sha256", chunk_size=65536)
            cls_name = img_path.parent.name
            records.append({
                "image_id": idx,
                "rel_path": img_path.relative_to(class_root).as_posix(),  # مسار محمول بصيغة /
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

# ---------------------------------------------------------
# الفرع (أ): إنشاء عقد التقسيم لأول مرة (قائد الفريق أو المصحّح)
# ---------------------------------------------------------
if not SPLITS_CSV.exists():
    print("\n[MODE: CREATE CONTRACT] splits.csv not found. Running full audit & splitting...")
    df_raw, corrupted_files = run_full_image_audit(CLASS_ROOT, CLASS_NAMES, CLASS_TO_IDX)
    n_raw_images = len(df_raw)
    n_corrupted = len(corrupted_files)

    print("\n" + "=" * 65)
    print("DATASET AUDIT SUMMARY")
    print("=" * 65)
    print(f"Total valid images   : {n_raw_images}")
    print(f"Corrupted images     : {n_corrupted}")
    print(f"Unique resolutions   : {df_raw[['width', 'height']].drop_duplicates().values.tolist()}")
    print(f"Unique color modes   : {df_raw['mode'].unique().tolist()}")

    # إزالة الصور المتطابقة تماماً (Exact SHA-256 Duplicates) قبل التقسيم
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

    # تقسيم طبقي من مرحلتين: 70% Train / 15% Validation / 15% Test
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

    # التحقق الصارم من عدم وجود تسريب قبل الحفظ
    id_ov, path_ov, hash_ov = verify_zero_leakage(df_clean)

    # حفظ العقد المشترك بدون abs_path وبمسارات POSIX موحّدة (/)
    export_cols = ["image_id", "rel_path", "class_name", "label", "width", "height", "mode", "sha256", "split"]
    df_export = df_clean[export_cols].copy()
    df_export["rel_path"] = df_export["rel_path"].str.replace("\\", "/", regex=False)
    df_export.to_csv(SPLITS_CSV, index=False)

    splits_csv_sha256 = compute_file_hash(SPLITS_CSV, "sha256")
    print(f"\nSaved portable splits manifest (no abs_path): {SPLITS_CSV}")
    print(f"OFFICIAL splits.csv SHA-256 (copy this to EXPECTED_SPLITS_SHA256 for teammates):")
    print(f"  >>> {splits_csv_sha256} <<<")

# ---------------------------------------------------------
# الفرع (ب): تحميل العقد المشترك والتحقق من بصمته (الزملاء)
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
        print("[NOTE] EXPECTED_SPLITS_SHA256 is None; paste official hash from dataset_docs.txt for strict check.")

    df_clean = pd.read_csv(SPLITS_CSV)
    # ضمان عدم وجود abs_path قديم مخزّن بالخطأ
    if "abs_path" in df_clean.columns:
        df_clean = df_clean.drop(columns=["abs_path"])

    # التحقق الصارم من عدم وجود تسريب حتى عند التحميل
    id_ov, path_ov, hash_ov = verify_zero_leakage(df_clean)

    if RUN_FULL_AUDIT_ON_LOAD:
        df_raw, corrupted_files = run_full_image_audit(CLASS_ROOT, CLASS_NAMES, CLASS_TO_IDX)
        n_raw_images = len(df_raw)
        n_corrupted = len(corrupted_files)
        n_exact_dups = int(df_raw["sha256"].duplicated().sum())
    else:
        # قيم موثّقة تلقائياً من الأرشيف القياسي دون إعادة فحص 27,000 بصمة
        n_raw_images = sum(
            1 for cls in CLASS_NAMES for p in (CLASS_ROOT / cls).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        n_corrupted = 0
        n_exact_dups = n_raw_images - len(df_clean)

# ---------------------------------------------------------
# إعادة بناء المسار المحلي abs_path في الذاكرة فقط (لكي تعمل DataLoaders وPIL مباشرةً)
# ---------------------------------------------------------
df_clean["abs_path"] = df_clean["rel_path"].apply(lambda r: str(CLASS_ROOT / r))

# التحقق من وجود أول/آخر عينة وعينة عشوائية محلياً (وفحص كامل سريع للمسارات)
missing_files = [p for p in df_clean["abs_path"] if not os.path.exists(p)]
assert len(missing_files) == 0, f"Missing {len(missing_files)} image files locally! Sample: {missing_files[:3]}"

train_df = df_clean[df_clean["split"] == "train"].reset_index(drop=True)
val_df   = df_clean[df_clean["split"] == "val"].reset_index(drop=True)
test_df  = df_clean[df_clean["split"] == "test"].reset_index(drop=True)

# جدول توزيع الفئات عبر التقسيمات
split_table = pd.crosstab(df_clean["class_name"], df_clean["split"])[["train", "val", "test"]]
split_table["total"] = split_table.sum(axis=1)
split_table["train_%"] = (split_table["train"] / split_table["total"] * 100).round(2)

if not SPLIT_DIST_CSV.exists():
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
print("\nPer-class split distribution:")
print(split_table)


# %% [Cell 4] توليد المخرجات البصرية عالية الدقة (للورقة البحثية بصيغة IEEE)
# =============================================================================
# الخلية 4: شبكة صور نموذجية (من التدريب فقط) + مخطط توزيع الفئات (Stacked Bar)
# =============================================================================

sample_grid_path = ARTIFACTS_DIR / "fig1_eurosat_sample_grid.png"
dist_fig_path = ARTIFACTS_DIR / "fig2_eurosat_class_distribution.png"

# 1) شبكة صور نموذجية (10 فئات × 5 عينات من مجموعة التدريب فقط)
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

# 2) مخطط توزيع الفئات عبر التقسيمات الثلاثة
if FORCE_REGENERATE_FIGURES or not dist_fig_path.exists():
    fig, ax = plt.subplots(figsize=(11, 5.2))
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
        ax.text(idx, total + 55, str(total), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title(
        "EuroSAT (RGB) Class Distribution Across Leak-Free Stratified Splits (70/15/15)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Land-Use / Land-Cover Class", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, split_table["total"].max() * 1.13)
    ax.legend(
        title="Split",
        labels=["Train (70%)", "Validation (15%)", "Test (15%)"],
        frameon=True,
        loc="upper right",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.xticks(rotation=30, ha="right", fontsize=9.5)
    plt.tight_layout()

    fig.savefig(dist_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {dist_fig_path}")
else:
    print(f"Skipped (already exists): {dist_fig_path}")


# %% [Cell 5] توليد ملف التوثيق المطلوب dataset_docs.txt (Attachment 3)
# =============================================================================
# الخلية 5: توليد ملف التوثيق الكامل dataset_docs.txt وإحصائياته وبصمات التحقق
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
Total Raw Images: {n_raw_images}
Duplicates Rmvd : {n_exact_dups} (exact SHA-256 content deduplication)
Final Images    : {len(df_clean)}
Corrupted Files : {n_corrupted}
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
- For team members (Google Drive shared folder):
  1. Add shortcut of '{SHARED_DRIVE_FOLDER_NAME}' from "Shared with me" to "My Drive".
  2. Set USE_DRIVE = True and paste EXPECTED_SPLITS_SHA256 = "{splits_csv_sha256}".
  3. Run Cells 1-3: copies EuroSAT_RGB.zip locally, extracts locally, verifies contract.
- For independent reproduction / grader (without Drive):
  1. Set USE_DRIVE = False and EXPECTED_SPLITS_SHA256 = None.
  2. Run Cells 1-5: downloads EuroSAT_RGB.zip from Zenodo, verifies MD5/SHA-256,
     recreates stratified 70/15/15 splits with SEED={SEED}, exports all figures & docs.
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