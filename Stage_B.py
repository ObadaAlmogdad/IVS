"""
===============================================================================
SVU — MSAI | Course: WVS — Intelligent Vision Systems (S26)
Stage B: Image Preprocessing, Justification & Ablation Study
Dataset: EuroSAT (RGB) — 10 LULC classes, 64x64 Sentinel-2 patches
File   : stage_b_preprocessing.py
===============================================================================
"""

# #############################################################################
#                                   STAGE B
#             IMAGE PREPROCESSING, JUSTIFICATION & ABLATION STUDY
# -----------------------------------------------------------------------------
#   Cell 6  : Setup & Preprocessing Functions
#   Cell 7  : Resizing: Resolution & Memory Budget
#   Cell 8  : Contrast & Noise: Before/After Comparison
#   Cell 9  : Color vs. Grayscale
#   Cell 10 : Ablation Study (Validation Split)
#   Cell 11 : Normalization, Augmentation & Saved Config
# #############################################################################

# %% [Stage B - Cell 6] Setup & Preprocessing Functions
# =============================================================================
# Stage B - Cell 6: Setup & Preprocessing Functions
# -----------------------------------------------------------------------------
#   - Run Cells 1-3 first
# =============================================================================

import time

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torchvision import transforms

# -------------------------
# Stage B Control Flags
# -------------------------
FORCE_REGENERATE_PREPROCESSING = False  # Set True once to regenerate the outputs

IMAGE_SIZE = 64
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (4, 4)

ABLATION_TRAIN_SIZE = 6000
ABLATION_SEEDS = [42, 43, 44]
ABLATION_PCA_COMPONENTS = 100
ABLATION_SVM_C = 10.0
MIN_PRACTICAL_GAIN = 0.01

PREP_DIR = ARTIFACTS_DIR / "preprocessing"
PREP_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# 1) Load Images
# -------------------------
def load_images(df: pd.DataFrame, desc: str) -> np.ndarray:
    images = np.empty((len(df), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i, p in enumerate(tqdm(df["abs_path"], desc=desc)):
        with Image.open(p) as im:
            images[i] = np.asarray(im.convert("RGB"))
    return images

# -------------------------
# 2) Preprocessing Functions
# -------------------------
def apply_clahe(img: np.ndarray, clip_limit: float = CLAHE_CLIP_LIMIT) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def apply_hist_eq(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def apply_gaussian(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (3, 3), 0)

def apply_median(img: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(img, 3)

def apply_bilateral(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=2)

def apply_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def apply_resize(img: np.ndarray, size: int) -> np.ndarray:
    interpolation = cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interpolation)

# -------------------------
# 3) Preprocessing Variants
# -------------------------
BASELINE_NAME = "RGB baseline"
VARIANTS = {
    BASELINE_NAME: lambda im: im,
    "Grayscale": apply_grayscale,
    "Resize 32x32": lambda im: apply_resize(im, 32),
    "Histogram equalization": apply_hist_eq,
    "CLAHE": apply_clahe,
    "Gaussian 3x3": apply_gaussian,
    "Median 3x3": apply_median,
    "Bilateral": apply_bilateral,
    "Bilateral + CLAHE": lambda im: apply_clahe(apply_bilateral(im)),
}

def apply_variant(images: np.ndarray, name: str) -> np.ndarray:
    return np.stack([VARIANTS[name](im) for im in images])

# -------------------------
# 4) Load Train & Validation Splits
# -------------------------
X_train_raw = load_images(train_df, "Loading train images")
X_val_raw = load_images(val_df, "Loading val images")
y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()

print("\n" + "=" * 65)
print("STAGE B SETUP")
print("=" * 65)
print(f"PREP_DIR   : {PREP_DIR}")
print(f"X_train_raw: {X_train_raw.shape} ({X_train_raw.nbytes / 1024**2:.0f} MB, uint8)")
print(f"X_val_raw  : {X_val_raw.shape} ({X_val_raw.nbytes / 1024**2:.0f} MB, uint8)")
print("Test split : NOT loaded in Stage B")


# %% [Stage B - Cell 7] Resizing: Resolution & Memory Budget
# =============================================================================
# Stage B - Cell 7: Resizing: Resolution & Memory Budget
# =============================================================================

resolution_csv = PREP_DIR / "resolution_budget.csv"

# 1) Cost of each input size
resolution_rows = []
for size in [32, 64, 128, 224]:
    n_features = size * size * 3
    resolution_rows.append({
        "input_size": f"{size}x{size}",
        "features_rgb": n_features,
        "train_matrix_float32_gb": round(len(train_df) * n_features * 4 / 1024**3, 2),
        "metres_per_pixel": 640 / size,
        "adds_real_detail": "no (upsampled)" if size > 64 else "yes" if size == 64 else "no (detail lost)",
    })
# 2) Print table
resolution_table = pd.DataFrame(resolution_rows)

print("\n" + "=" * 65)
print("RESOLUTION & MEMORY BUDGET")
print("=" * 65)
print(resolution_table.to_string(index=False))

# 3) Save table
if FORCE_REGENERATE_PREPROCESSING or not resolution_csv.exists():
    resolution_table.to_csv(resolution_csv, index=False)
    print(f"Saved: {resolution_csv}")
else:
    print(f"Skipped (already exists): {resolution_csv}")


# %% [Stage B - Cell 8] Contrast & Noise: Before/After Comparison
# =============================================================================
# Stage B - Cell 8: Contrast & Noise: Before/After Comparison
# =============================================================================

steps_fig_path = PREP_DIR / "fig3_preprocessing_steps.png"
clahe_fig_path = PREP_DIR / "fig4_clahe_clip_limits.png"
image_stats_csv = PREP_DIR / "image_statistics.csv"

# 1) Sample of training images
STATS_PER_CLASS = 100
rng = np.random.default_rng(SEED)
stats_idx = np.concatenate([
    rng.choice(np.flatnonzero(y_train == c), size=STATS_PER_CLASS, replace=False)
    for c in range(len(CLASS_NAMES))
])

# 2) Contrast, noise & edge measurements
def measure_image(img: np.ndarray):
    light = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(light, -1, kernel)[1:-1, 1:-1]
    noise = np.sqrt(np.pi / 2) * np.abs(response).mean() / 6.0
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    return light.std(), noise, np.sqrt(gx**2 + gy**2).mean()

# 3) Preprocessing steps
STATS_VARIANTS = {
    "Original": lambda im: im,
    "Histogram equalization": apply_hist_eq,
    "CLAHE (clip 1.0)": lambda im: apply_clahe(im, 1.0),
    "CLAHE (clip 2.0)": lambda im: apply_clahe(im, 2.0),
    "CLAHE (clip 4.0)": lambda im: apply_clahe(im, 4.0),
    "Gaussian 3x3": apply_gaussian,
    "Median 3x3": apply_median,
    "Bilateral": apply_bilateral,
}

# 4) Average over the sample
stats_rows = []
for name, fn in STATS_VARIANTS.items():
    contrast, noise, edges = np.mean([measure_image(fn(X_train_raw[i])) for i in stats_idx], axis=0)
    stats_rows.append({"variant": name, "contrast_std_L": contrast, "noise": noise, "edges": edges})
image_stats = pd.DataFrame(stats_rows)
for col in ["contrast_std_L", "noise", "edges"]:
    image_stats[f"{col}_ratio"] = image_stats[col] / image_stats[col].iloc[0]
image_stats = image_stats.round(3)

print("\n" + "=" * 65)
print(f"IMAGE STATISTICS ({len(stats_idx)} TRAINING IMAGES)")
print("=" * 65)
print(image_stats.to_string(index=False))

# 5) Save table
if FORCE_REGENERATE_PREPROCESSING or not image_stats_csv.exists():
    image_stats.to_csv(image_stats_csv, index=False)
    print(f"Saved: {image_stats_csv}")
else:
    print(f"Skipped (already exists): {image_stats_csv}")

# 6) Plot helper
def plot_image_grid(row_names, columns, title, save_path):
    fig, axes = plt.subplots(
        len(row_names), len(columns), figsize=(1.75 * len(columns), 1.85 * len(row_names) + 0.8)
    )
    for row_idx, cls_name in enumerate(row_names):
        img = X_train_raw[stats_idx[CLASS_TO_IDX[cls_name] * STATS_PER_CLASS]]
        for col_idx, (col_name, fn) in enumerate(columns.items()):
            ax = axes[row_idx, col_idx]
            out = fn(img)
            ax.imshow(out, cmap="gray" if out.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_name, fontsize=9, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls_name, fontsize=9, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {save_path}")

FIGURE_CLASSES = ["Forest", "Highway", "Industrial", "River", "SeaLake"]

# 7) Figure 3: all preprocessing steps
if FORCE_REGENERATE_PREPROCESSING or not steps_fig_path.exists():
    plot_image_grid(
        FIGURE_CLASSES,
        {
            "Original": lambda im: im,
            "Resize 32x32": lambda im: apply_resize(im, 32),
            "Grayscale": apply_grayscale,
            "Hist. eq.": apply_hist_eq,
            "CLAHE": apply_clahe,
            "Gaussian": apply_gaussian,
            "Median": apply_median,
            "Bilateral": apply_bilateral,
        },
        "EuroSAT (RGB) — Effect of Each Preprocessing Step (Training Images)",
        steps_fig_path,
    )
else:
    print(f"Skipped (already exists): {steps_fig_path}")

# 8) Figure 4: CLAHE clip limit
if FORCE_REGENERATE_PREPROCESSING or not clahe_fig_path.exists():
    plot_image_grid(
        FIGURE_CLASSES,
        {
            "Original": lambda im: im,
            "Clip 1.0": lambda im: apply_clahe(im, 1.0),
            "Clip 2.0": lambda im: apply_clahe(im, 2.0),
            "Clip 4.0": lambda im: apply_clahe(im, 4.0),
        },
        "CLAHE Clip Limit: Contrast vs. Noise",
        clahe_fig_path,
    )
else:
    print(f"Skipped (already exists): {clahe_fig_path}")


# %% [Stage B - Cell 9] Color vs. Grayscale
# =============================================================================
# Stage B - Cell 9: Color vs. Grayscale
# =============================================================================

color_fig_path = PREP_DIR / "fig5_class_mean_colors.png"

# 1) Mean color per image
train_channel_means = X_train_raw.reshape(len(X_train_raw), -1, 3).mean(axis=1)
train_gray_means = train_channel_means @ np.array([0.299, 0.587, 0.114])
chroma = {
    "Gray level": train_gray_means,
    "R - G": train_channel_means[:, 0] - train_channel_means[:, 1],
    "B - G": train_channel_means[:, 2] - train_channel_means[:, 1],
}

# 2) ANOVA F-ratio
def anova_f_ratio(values: np.ndarray, labels: np.ndarray) -> float:
    groups = [values[labels == c] for c in np.unique(labels)]
    between = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups) / (len(groups) - 1)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(values) - len(groups))
    return between / within

# 3) Print scores
print("\n" + "=" * 65)
print("CLASS SEPARABILITY OF SIMPLE IMAGE MEANS (TRAIN ONLY)")
print("=" * 65)
for name, values in chroma.items():
    print(f"{name:<11}: F-ratio = {anova_f_ratio(values, y_train):.0f}")

# 4) Figure 5: mean color per class
if FORCE_REGENERATE_PREPROCESSING or not color_fig_path.exists():
    fig, ax = plt.subplots(figsize=(8, 5.6))
    palette = sns.color_palette("tab10", len(CLASS_NAMES))
    for c, cls_name in enumerate(CLASS_NAMES):
        rg, bg = chroma["R - G"][y_train == c], chroma["B - G"][y_train == c]
        ax.errorbar(
            rg.mean(), bg.mean(), xerr=rg.std() / 2, yerr=bg.std() / 2,
            fmt="o", markersize=9, capsize=3, elinewidth=1.2, color=palette[c], label=cls_name,
        )
    ax.set_title("Mean Color per Class (Lost by Grayscale Conversion)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Mean R - G (bars: ± 0.5 std)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Mean B - G (bars: ± 0.5 std)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=9)
    ax.grid(linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(color_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {color_fig_path}")
else:
    print(f"Skipped (already exists): {color_fig_path}")


# %% [Stage B - Cell 10] Ablation Study (Validation Split)
# =============================================================================
# Stage B - Cell 10: Ablation Study (Validation Split)
# -----------------------------------------------------------------------------
#   - Proxy: StandardScaler -> PCA -> RBF SVM (fixed settings)
#   - Decision rule: a variant replaces RGB only if it
#       (1) wins on all three training subsets,
#       (2) has mean gain > std of the gains, and
#       (3) has mean gain >= MIN_PRACTICAL_GAIN
# =============================================================================

ablation_csv = PREP_DIR / "ablation_results.csv"
ablation_runs_csv = PREP_DIR / "ablation_runs.csv"
ablation_fig_path = PREP_DIR / "fig6_preprocessing_ablation.png"

# 1) Train & score the proxy
def score_variant(X_tr: np.ndarray, X_va: np.ndarray, subset_idx: np.ndarray, seed: int) -> dict:
    model = make_pipeline(
        StandardScaler(copy=False),
        PCA(n_components=ABLATION_PCA_COMPONENTS, copy=False, svd_solver="randomized", random_state=seed),
        SVC(kernel="rbf", C=ABLATION_SVM_C, gamma="scale"),
    )
    t0 = time.perf_counter()
    model.fit(X_tr[subset_idx].reshape(len(subset_idx), -1).astype(np.float32), y_train[subset_idx])
    fit_seconds = time.perf_counter() - t0
    y_pred = model.predict(X_va.reshape(len(X_va), -1).astype(np.float32))
    return {
        "macro_f1": f1_score(y_val, y_pred, average="macro"),
        "weighted_f1": f1_score(y_val, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_val, y_pred),
        "fit_seconds": fit_seconds,
    }

# 2) Run all variants
if FORCE_REGENERATE_PREPROCESSING or not ablation_runs_csv.exists():
    subsets = {}
    for seed in ABLATION_SEEDS:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=ABLATION_TRAIN_SIZE, random_state=seed)
        subsets[seed] = next(splitter.split(np.zeros(len(y_train)), y_train))[0]

    run_rows = []
    for name in tqdm(VARIANTS, desc="Ablation variants"):
        X_tr, X_va = apply_variant(X_train_raw, name), apply_variant(X_val_raw, name)
        for seed, subset_idx in subsets.items():
            run_rows.append({"variant": name, "seed": seed, **score_variant(X_tr, X_va, subset_idx, seed)})
        del X_tr, X_va
    ablation_runs = pd.DataFrame(run_rows)
    ablation_runs.to_csv(ablation_runs_csv, index=False)
    print(f"Saved: {ablation_runs_csv}")
else:
    ablation_runs = pd.read_csv(ablation_runs_csv)
    print(f"Skipped (already exists): {ablation_runs_csv}")

# 3) Summarize results
f1_by_seed = ablation_runs.pivot(index="variant", columns="seed", values="macro_f1").loc[list(VARIANTS)]
gains = f1_by_seed - f1_by_seed.loc[BASELINE_NAME]
metric_means = ablation_runs.groupby("variant")[["weighted_f1", "accuracy", "fit_seconds"]].mean()

ablation_table = pd.DataFrame({
    "macro_f1_mean": f1_by_seed.mean(axis=1),
    "macro_f1_std": f1_by_seed.std(axis=1),
    "gain_mean": gains.mean(axis=1),
    "gain_std": gains.std(axis=1),
}).join(metric_means)
ablation_table["accepted"] = (
    (gains > 0).all(axis=1)
    & (ablation_table["gain_mean"] > ablation_table["gain_std"])
    & (ablation_table["gain_mean"] >= MIN_PRACTICAL_GAIN)
)

# 4) Apply decision rule
accepted = ablation_table[ablation_table["accepted"]]
SELECTED_VARIANT = accepted["macro_f1_mean"].idxmax() if len(accepted) else BASELINE_NAME

print("\n" + "=" * 65)
print("PREPROCESSING ABLATION (VALIDATION SPLIT, PROXY PCA + RBF SVM)")
print("=" * 65)
print(ablation_table.round(4).to_string())
print(f"\nSelected preprocessing: {SELECTED_VARIANT}")

# 5) Save table
if FORCE_REGENERATE_PREPROCESSING or not ablation_csv.exists():
    ablation_table.round(4).to_csv(ablation_csv)
    print(f"Saved: {ablation_csv}")
else:
    print(f"Skipped (already exists): {ablation_csv}")

# 6) Figure 6: ablation results
if FORCE_REGENERATE_PREPROCESSING or not ablation_fig_path.exists():
    plot_df = ablation_table.sort_values("macro_f1_mean")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(
        plot_df.index, plot_df["macro_f1_mean"], xerr=plot_df["macro_f1_std"], capsize=3,
        color=["#ff7f0e" if v == BASELINE_NAME else "#1f77b4" for v in plot_df.index],
        edgecolor="white", linewidth=0.6,
    )
    for idx, mean in enumerate(plot_df["macro_f1_mean"]):
        ax.text(0.01, idx, f"{mean:.3f}", va="center", color="white", fontsize=9, fontweight="bold")
    ax.axvline(ablation_table.loc[BASELINE_NAME, "macro_f1_mean"], color="gray", linestyle="--", linewidth=1)
    ax.set_xlim(0, plot_df["macro_f1_mean"].max() * 1.12)
    ax.set_title("Preprocessing Ablation (Proxy PCA + SVM, Validation Split)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Macro-F1 (mean ± std over 3 training subsets)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(ablation_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {ablation_fig_path}")
else:
    print(f"Skipped (already exists): {ablation_fig_path}")


# %% [Stage B - Cell 11] Normalization, Augmentation & Saved Config
# =============================================================================
# Stage B - Cell 11: Normalization, Augmentation & Saved Config
# =============================================================================

config_path = PREP_DIR / "preprocessing_config.json"
augment_fig_path = PREP_DIR / "fig7_augmentation_examples.png"

# 1) Channel mean & std (train only)
X_train_prep = apply_variant(X_train_raw, SELECTED_VARIANT)
if X_train_prep.ndim == 3:
    X_train_prep = X_train_prep[..., None]
n_channels = X_train_prep.shape[-1]
mean_255, std_255 = cv2.meanStdDev(X_train_prep.reshape(-1, X_train_prep.shape[2], n_channels))
channel_mean = [float(v) / 255.0 for v in mean_255.ravel()]
channel_std = [float(v) / 255.0 for v in std_255.ravel()]

print("\n" + "=" * 65)
print("TRAIN-ONLY CHANNEL STATISTICS (SCALE 0-1)")
print("=" * 65)
print(f"Mean: {[round(v, 4) for v in channel_mean]}")
print(f"Std : {[round(v, 4) for v in channel_std]}")

# 2) CNN transforms
class SelectedPreprocessing:
    def __call__(self, img: Image.Image) -> Image.Image:
        return Image.fromarray(VARIANTS[SELECTED_VARIANT](np.asarray(img.convert("RGB"))))

class RandomRotate90:
    def __call__(self, img: Image.Image) -> Image.Image:
        return img.rotate(90 * int(torch.randint(0, 4, (1,))))

augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    RandomRotate90(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
])
to_normalized_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(channel_mean, channel_std),
])
train_transform = transforms.Compose([SelectedPreprocessing(), augmentation, to_normalized_tensor])
eval_transform = transforms.Compose([SelectedPreprocessing(), to_normalized_tensor])

# 3) Figure 7: augmentation examples
if FORCE_REGENERATE_PREPROCESSING or not augment_fig_path.exists():
    torch.manual_seed(SEED)
    n_aug = 6
    fig, axes = plt.subplots(len(FIGURE_CLASSES), n_aug + 1, figsize=(1.6 * (n_aug + 1), 1.7 * len(FIGURE_CLASSES) + 0.7))
    for row_idx, cls_name in enumerate(FIGURE_CLASSES):
        img = SelectedPreprocessing()(Image.fromarray(X_train_raw[stats_idx[CLASS_TO_IDX[cls_name] * STATS_PER_CLASS]]))
        for col_idx in range(n_aug + 1):
            ax = axes[row_idx, col_idx]
            ax.imshow(img if col_idx == 0 else augmentation(img), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title("Original" if col_idx == 0 else f"Aug. {col_idx}", fontsize=9, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls_name, fontsize=9, fontweight="bold")
    fig.suptitle("Training-Only Augmentation (Flips, 90° Rotations, Mild Color Jitter)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(augment_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {augment_fig_path}")
else:
    print(f"Skipped (already exists): {augment_fig_path}")

# 4) Save config
preprocessing_config = {
    "selected_variant": SELECTED_VARIANT,
    "image_size": 32 if SELECTED_VARIANT == "Resize 32x32" else IMAGE_SIZE,
    "color_mode": "grayscale" if SELECTED_VARIANT == "Grayscale" else "RGB",
    "clahe": {"clip_limit": CLAHE_CLIP_LIMIT, "tile_grid": list(CLAHE_TILE_GRID), "channel": "L (LAB)"},
    "channel_mean_train": channel_mean,
    "channel_std_train": channel_std,
    "augmentation_train_only": ["horizontal flip", "vertical flip", "rotation by k*90 degrees",
                                "color jitter 0.1 (brightness, contrast, saturation)"],
    "ablation_protocol": {
        "scored_on": "validation split",
        "train_subset_size": ABLATION_TRAIN_SIZE,
        "seeds": ABLATION_SEEDS,
        "pca_components": ABLATION_PCA_COMPONENTS,
        "svm": {"kernel": "rbf", "C": ABLATION_SVM_C, "gamma": "scale"},
        "min_practical_gain": MIN_PRACTICAL_GAIN,
    },
    "splits_csv_sha256": splits_csv_sha256,
    "random_seed": SEED,
}

if FORCE_REGENERATE_PREPROCESSING or not config_path.exists():
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(preprocessing_config, f, indent=2)
    print(f"Saved preprocessing contract to: {config_path}")
else:
    with open(config_path, "r", encoding="utf-8") as f:
        saved_config = json.load(f)
    assert saved_config["selected_variant"] == SELECTED_VARIANT, "Selected preprocessing differs from saved contract!"
    assert saved_config["splits_csv_sha256"] == splits_csv_sha256, "Saved contract belongs to a different split!"
    assert np.allclose(saved_config["channel_mean_train"], channel_mean, atol=1e-4), "Channel mean mismatch!"
    assert np.allclose(saved_config["channel_std_train"], channel_std, atol=1e-4), "Channel std mismatch!"
    print(f"Skipped (already exists, verified): {config_path}")

print("\n" + "=" * 65)
print("FINAL PREPROCESSING")
print("=" * 65)
print(f"Selected preprocessing : {SELECTED_VARIANT}")
