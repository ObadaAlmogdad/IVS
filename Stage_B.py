"""
===============================================================================
SVU — MSAI | Course: WVS — Intelligent Vision Systems (S26)
Stage B: Image Preprocessing, Justification & Ablation Study
Dataset: EuroSAT (RGB) — 10 LULC classes, 64x64 Sentinel-2 patches
File   : stage_b_preprocessing.py
===============================================================================
"""

# #############################################################################
#                                  STAGE B
#              IMAGE PREPROCESSING, JUSTIFICATION & ABLATION STUDY
# -----------------------------------------------------------------------------
#   Cell 6  : Setup, control flags, and preprocessing functions
#   Cell 7  : Resizing        -> resolution vs. memory budget
#   Cell 8  : CLAHE, denoising -> before/after figures and measurements
#   Cell 9  : Grayscale       -> how much class information color carries
#   Cell 10 : Ablation study  -> compare all variants on the validation split
#   Cell 11 : Normalization, augmentation, and the saved preprocessing config
#
#   Input  : train_df and val_df from Stage A (Cells 1-3)
#   Output : artifacts/preprocessing/
# #############################################################################

# %% [Stage B - Cell 6] Stage B Setup, Control Flags & Preprocessing Functions
# =============================================================================
# Stage B - Cell 6: Stage B Configuration and Reusable Preprocessing Functions
# -----------------------------------------------------------------------------
# Usage guide:
#   - Run Cells 1-3 (Stage A) first in the same session. This stage needs:
#       train_df, val_df, CLASS_NAMES, ARTIFACTS_DIR, SEED
#   - The test split is never loaded, viewed, or scored anywhere in Stage B.
#   - One-time refresh after changing this stage (one member only):
#       Set FORCE_REGENERATE_PREPROCESSING = True, run Cells 6-11 once,
#       inspect the outputs, then switch it back to False.
# =============================================================================

# Extra libraries for Stage B (the others are already imported in Cell 1)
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
# Overwrite protection flag (leave False during normal team runs)
FORCE_REGENERATE_PREPROCESSING = False

IMAGE_SIZE = 64                    # Native EuroSAT resolution (see Cell 7)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (4, 4)           # 4x4 tiles of 16x16 pixels on a 64x64 image

# Fixed proxy classifier used to compare preprocessing variants (not the final SVM)
ABLATION_TRAIN_SIZE = 6000         # Stratified subset of the training split
ABLATION_SEEDS = [42, 43, 44]      # Repeated subsets, to report mean and std
ABLATION_PCA_COMPONENTS = 100
ABLATION_SVM_C = 10.0
MIN_PRACTICAL_GAIN = 0.01          # Smallest Macro-F1 gain worth an extra step

# All Stage B outputs are saved in this folder
PREP_DIR = ARTIFACTS_DIR / "preprocessing"
PREP_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# 1) Image Loading (uint8 RGB, local disk)
# -------------------------
def load_images(df: pd.DataFrame, desc: str) -> np.ndarray:
    """Read all images of one split into a single (N, 64, 64, 3) uint8 array."""
    images = np.empty((len(df), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i, p in enumerate(tqdm(df["abs_path"], desc=desc)):
        with Image.open(p) as im:
            images[i] = np.asarray(im.convert("RGB"))
    return images

# -------------------------
# 2) Single-Image Preprocessing Functions (uint8 RGB in, uint8 out)
# -------------------------
def apply_clahe(img: np.ndarray, clip_limit: float = CLAHE_CLIP_LIMIT) -> np.ndarray:
    """CLAHE on the L channel of LAB only, so hue is preserved."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def apply_hist_eq(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization on the L channel of LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def apply_gaussian(img: np.ndarray) -> np.ndarray:
    """Gaussian filter: smooths noise, but also blurs edges."""
    return cv2.GaussianBlur(img, (3, 3), 0)

def apply_median(img: np.ndarray) -> np.ndarray:
    """Median filter: removes isolated noisy pixels, may erase thin lines."""
    return cv2.medianBlur(img, 3)

def apply_bilateral(img: np.ndarray) -> np.ndarray:
    """Bilateral filter: smooths flat areas while preserving strong edges."""
    return cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=2)

def apply_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert RGB to one luminance channel (all color information is lost)."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def apply_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Resize to size x size (area averaging to shrink, bicubic to enlarge)."""
    interpolation = cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interpolation)

# -------------------------
# 3) Preprocessing Variants Compared in the Ablation (Cell 10)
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
    """Apply one named preprocessing variant to every image."""
    return np.stack([VARIANTS[name](im) for im in images])

# -------------------------
# 4) Load Training and Validation Images Only
# -------------------------
# Training images are used for fitting, validation images only for comparison
X_train_raw = load_images(train_df, "Loading train images")
X_val_raw = load_images(val_df, "Loading val images")
# Integer class labels (0-9), in the same order as the images
y_train = train_df["label"].to_numpy()
y_val = val_df["label"].to_numpy()

print("\n" + "=" * 65)
print("STAGE B SETUP")
print("=" * 65)
print(f"PREP_DIR   : {PREP_DIR}")
print(f"X_train_raw: {X_train_raw.shape} ({X_train_raw.nbytes / 1024**2:.0f} MB, uint8)")
print(f"X_val_raw  : {X_val_raw.shape} ({X_val_raw.nbytes / 1024**2:.0f} MB, uint8)")
print("Test split : NOT loaded in Stage B")


# %% [Stage B - Cell 7] Resolution & Memory Budget (Resizing Justification)
# =============================================================================
# Stage B - Cell 7: Input Size vs. Feature Dimension and Memory Budget
# -----------------------------------------------------------------------------
# The memory column is the float32 training matrix needed by the PCA + SVM
# pipeline. The accuracy effect of downscaling is measured in Cell 10.
# =============================================================================

resolution_csv = PREP_DIR / "resolution_budget.csv"

# 1) Compute the cost of each candidate input size
resolution_rows = []
for size in [32, 64, 128, 224]:
    # Values per RGB image after flattening (the length of one SVM input vector)
    n_features = size * size * 3
    resolution_rows.append({
        "input_size": f"{size}x{size}",
        "features_rgb": n_features,
        # float32 = 4 bytes per value; 1024**3 converts bytes to GB
        "train_matrix_float32_gb": round(len(train_df) * n_features * 4 / 1024**3, 2),
        # Each patch covers 640 m x 640 m on the ground (64 pixels x 10 m)
        "metres_per_pixel": 640 / size,
        "adds_real_detail": "no (upsampled)" if size > 64 else "yes" if size == 64 else "no (detail lost)",
    })
# 2) Print the comparison table
resolution_table = pd.DataFrame(resolution_rows)

print("\n" + "=" * 65)
print("RESOLUTION & MEMORY BUDGET")
print("=" * 65)
print(resolution_table.to_string(index=False))

# 3) Save the table for the report
if FORCE_REGENERATE_PREPROCESSING or not resolution_csv.exists():
    resolution_table.to_csv(resolution_csv, index=False)
    print(f"Saved: {resolution_csv}")
else:
    print(f"Skipped (already exists): {resolution_csv}")


# %% [Stage B - Cell 8] Before/After Visuals and Contrast, Noise & Edge Measurements
# =============================================================================
# Stage B - Cell 8: Visual Demonstration of Each Step + Quantitative Image Statistics
# -----------------------------------------------------------------------------
# Measured on a fixed stratified sample of training images only:
#   - Contrast : std of the L channel (higher = more contrast)
#   - Noise    : robust noise estimate (Immerkaer), ratio to the original image
#   - Edges    : mean Sobel gradient magnitude, ratio to the original image
# =============================================================================

steps_fig_path = PREP_DIR / "fig3_preprocessing_steps.png"
clahe_fig_path = PREP_DIR / "fig4_clahe_clip_limits.png"
image_stats_csv = PREP_DIR / "image_statistics.csv"

# 1) Pick a fixed random sample: the same number of training images from each class
STATS_PER_CLASS = 100
rng = np.random.default_rng(SEED)
stats_idx = np.concatenate([
    rng.choice(np.flatnonzero(y_train == c), size=STATS_PER_CLASS, replace=False)
    for c in range(len(CLASS_NAMES))
])

# 2) Measure one image
def measure_image(img: np.ndarray):
    """Return contrast, estimated noise, and edge strength of the L channel."""
    # Work on lightness only, so color does not affect the measurements
    light = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    # Noise: this filter cancels smooth areas and edges, leaving mostly pixel noise
    # (very fine texture is also counted, so the value is an approximation)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(light, -1, kernel)[1:-1, 1:-1]
    noise = np.sqrt(np.pi / 2) * np.abs(response).mean() / 6.0
    # Edges: strength of the horizontal and vertical brightness changes
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    return light.std(), noise, np.sqrt(gx**2 + gy**2).mean()

# 3) Preprocessing steps to measure, including three CLAHE strengths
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

# 4) Average the measurements of each step over the whole sample
stats_rows = []
for name, fn in STATS_VARIANTS.items():
    contrast, noise, edges = np.mean([measure_image(fn(X_train_raw[i])) for i in stats_idx], axis=0)
    stats_rows.append({"variant": name, "contrast_std_L": contrast, "noise": noise, "edges": edges})
image_stats = pd.DataFrame(stats_rows)
# Ratio to the original image: above 1 = increased, below 1 = reduced
for col in ["contrast_std_L", "noise", "edges"]:
    image_stats[f"{col}_ratio"] = image_stats[col] / image_stats[col].iloc[0]
image_stats = image_stats.round(3)

print("\n" + "=" * 65)
print(f"IMAGE STATISTICS ({len(stats_idx)} TRAINING IMAGES)")
print("=" * 65)
print(image_stats.to_string(index=False))

# 5) Save the measurements for the report
if FORCE_REGENERATE_PREPROCESSING or not image_stats_csv.exists():
    image_stats.to_csv(image_stats_csv, index=False)
    print(f"Saved: {image_stats_csv}")
else:
    print(f"Skipped (already exists): {image_stats_csv}")

# 6) Helper that draws one row per class and one column per processing step
def plot_image_grid(row_names, columns, title, save_path):
    """Rows = classes, columns = processing functions (one training image per class)."""
    fig, axes = plt.subplots(
        len(row_names), len(columns), figsize=(1.75 * len(columns), 1.85 * len(row_names) + 0.8)
    )
    for row_idx, cls_name in enumerate(row_names):
        # First sampled training image of this class
        img = X_train_raw[stats_idx[CLASS_TO_IDX[cls_name] * STATS_PER_CLASS]]
        for col_idx, (col_name, fn) in enumerate(columns.items()):
            ax = axes[row_idx, col_idx]
            out = fn(img)
            # Fixed 0-255 range, so brightness is comparable between columns
            ax.imshow(out, cmap="gray" if out.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            # Column titles on the first row, class names on the first column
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

# Five visually different classes used in the example figures
FIGURE_CLASSES = ["Forest", "Highway", "Industrial", "River", "SeaLake"]

# 7) Figure 3: every preprocessing step side by side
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

# 8) Figure 4: CLAHE clip limit, contrast gain vs. noise amplification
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


# %% [Stage B - Cell 9] Separability Check: Color vs. Grayscale
# =============================================================================
# Stage B - Cell 9: Mean Color per Class (Grayscale Justification)
# -----------------------------------------------------------------------------
# Compares how well simple image means separate the classes with and without
# color, using the ANOVA F-ratio (between-class / within-class variance).
# =============================================================================

color_fig_path = PREP_DIR / "fig5_class_mean_colors.png"

# 1) Average color of every training image (one R, G, B value per image)
train_channel_means = X_train_raw.reshape(len(X_train_raw), -1, 3).mean(axis=1)
# Standard luminance weights, the same as in grayscale conversion
train_gray_means = train_channel_means @ np.array([0.299, 0.587, 0.114])
# R - G and B - G describe color only; both are lost in a grayscale image
chroma = {
    "Gray level": train_gray_means,
    "R - G": train_channel_means[:, 0] - train_channel_means[:, 1],
    "B - G": train_channel_means[:, 2] - train_channel_means[:, 1],
}

# 2) Score how well one value separates the classes
def anova_f_ratio(values: np.ndarray, labels: np.ndarray) -> float:
    """Between-class variance / within-class variance (higher = better separated)."""
    # Split the values by class
    groups = [values[labels == c] for c in np.unique(labels)]
    # Between: distance of the class means from the overall mean
    between = sum(len(g) * (g.mean() - values.mean()) ** 2 for g in groups) / (len(groups) - 1)
    # Within: spread of the images inside each class
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(values) - len(groups))
    return between / within

# 3) Print the scores: gray level vs. the two color differences
print("\n" + "=" * 65)
print("CLASS SEPARABILITY OF SIMPLE IMAGE MEANS (TRAIN ONLY)")
print("=" * 65)
for name, values in chroma.items():
    print(f"{name:<11}: F-ratio = {anova_f_ratio(values, y_train):.0f}")

# 4) Figure 5: mean color of each class
if FORCE_REGENERATE_PREPROCESSING or not color_fig_path.exists():
    fig, ax = plt.subplots(figsize=(8, 5.6))
    palette = sns.color_palette("tab10", len(CLASS_NAMES))
    for c, cls_name in enumerate(CLASS_NAMES):
        # Point = class mean, bars = half a standard deviation on each side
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


# %% [Stage B - Cell 10] Preprocessing Ablation Study (Validation Split Only)
# =============================================================================
# Stage B - Cell 10: Same Proxy Classifier, Same Data, One Preprocessing Change at a Time
# -----------------------------------------------------------------------------
# Protocol:
#   - Proxy: StandardScaler -> PCA -> RBF SVM with fixed settings (no tuning here).
#   - Scaler and PCA are fit on the training subset only.
#   - Every variant uses the same three stratified training subsets, and is scored
#     on the full validation split.
#   - Decision rule: keep the plain RGB baseline unless a variant
#       (1) beats it on all three training subsets,
#       (2) has a mean Macro-F1 gain larger than the std of the paired gains, and
#       (3) has a mean Macro-F1 gain of at least MIN_PRACTICAL_GAIN.
#   - Disclosure: conditions 1 and 2 were set before the first run. Condition 3 was
#     added after it, because Gaussian 3x3 passed 1 and 2 with a gain of only 0.0013.
#     That is far below the sampling error of a 4,050-image validation split (about
#     0.008 for accuracy), so it is not evidence of a real improvement.
# =============================================================================

ablation_csv = PREP_DIR / "ablation_results.csv"
ablation_runs_csv = PREP_DIR / "ablation_runs.csv"
ablation_fig_path = PREP_DIR / "fig6_preprocessing_ablation.png"

# 1) Train and score the proxy classifier once
def score_variant(X_tr: np.ndarray, X_va: np.ndarray, subset_idx: np.ndarray, seed: int) -> dict:
    """Train the fixed proxy on one training subset and score it on validation."""
    # The scaler and PCA are inside the pipeline, so they learn from training data only
    model = make_pipeline(
        StandardScaler(copy=False),
        PCA(n_components=ABLATION_PCA_COMPONENTS, copy=False, svd_solver="randomized", random_state=seed),
        SVC(kernel="rbf", C=ABLATION_SVM_C, gamma="scale"),
    )
    t0 = time.perf_counter()
    # Flatten each image into one row of numbers, then train
    model.fit(X_tr[subset_idx].reshape(len(subset_idx), -1).astype(np.float32), y_train[subset_idx])
    fit_seconds = time.perf_counter() - t0
    # Score on validation images that were not used for training
    y_pred = model.predict(X_va.reshape(len(X_va), -1).astype(np.float32))
    return {
        "macro_f1": f1_score(y_val, y_pred, average="macro"),
        "weighted_f1": f1_score(y_val, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_val, y_pred),
        "fit_seconds": fit_seconds,
    }

# 2) Run every variant on every training subset (or load the saved runs)
if FORCE_REGENERATE_PREPROCESSING or not ablation_runs_csv.exists():
    # Draw the training subsets once, so every variant sees exactly the same images
    subsets = {}
    for seed in ABLATION_SEEDS:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=ABLATION_TRAIN_SIZE, random_state=seed)
        subsets[seed] = next(splitter.split(np.zeros(len(y_train)), y_train))[0]

    run_rows = []
    for name in tqdm(VARIANTS, desc="Ablation variants"):
        # Apply the same preprocessing to the training and validation images
        X_tr, X_va = apply_variant(X_train_raw, name), apply_variant(X_val_raw, name)
        for seed, subset_idx in subsets.items():
            run_rows.append({"variant": name, "seed": seed, **score_variant(X_tr, X_va, subset_idx, seed)})
        # Free memory before the next variant
        del X_tr, X_va
    ablation_runs = pd.DataFrame(run_rows)
    ablation_runs.to_csv(ablation_runs_csv, index=False)
    print(f"Saved: {ablation_runs_csv}")
else:
    ablation_runs = pd.read_csv(ablation_runs_csv)
    print(f"Skipped (already exists): {ablation_runs_csv}")

# 3) Summarize the runs
# Gain = variant Macro-F1 minus baseline Macro-F1, on the same training subset
f1_by_seed = ablation_runs.pivot(index="variant", columns="seed", values="macro_f1").loc[list(VARIANTS)]
gains = f1_by_seed - f1_by_seed.loc[BASELINE_NAME]
metric_means = ablation_runs.groupby("variant")[["weighted_f1", "accuracy", "fit_seconds"]].mean()

ablation_table = pd.DataFrame({
    "macro_f1_mean": f1_by_seed.mean(axis=1),
    "macro_f1_std": f1_by_seed.std(axis=1),
    "gain_mean": gains.mean(axis=1),
    "gain_std": gains.std(axis=1),
}).join(metric_means)
# Accepted only if all three conditions of the decision rule are met
ablation_table["accepted"] = (
    (gains > 0).all(axis=1)
    & (ablation_table["gain_mean"] > ablation_table["gain_std"])
    & (ablation_table["gain_mean"] >= MIN_PRACTICAL_GAIN)
)

# 4) Apply the decision rule: best accepted variant, otherwise keep the baseline
accepted = ablation_table[ablation_table["accepted"]]
SELECTED_VARIANT = accepted["macro_f1_mean"].idxmax() if len(accepted) else BASELINE_NAME

print("\n" + "=" * 65)
print("PREPROCESSING ABLATION (VALIDATION SPLIT, PROXY PCA + RBF SVM)")
print("=" * 65)
print(ablation_table.round(4).to_string())
print(f"\nSelected preprocessing: {SELECTED_VARIANT}")

# 5) Save the summary table for the report
if FORCE_REGENERATE_PREPROCESSING or not ablation_csv.exists():
    ablation_table.round(4).to_csv(ablation_csv)
    print(f"Saved: {ablation_csv}")
else:
    print(f"Skipped (already exists): {ablation_csv}")

# 6) Figure 6: comparison of all variants (baseline in orange)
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
    # Dashed line = baseline score, to make gains and losses easy to see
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


# %% [Stage B - Cell 11] Train-Only Normalization, Augmentation & Final Preprocessing Contract
# =============================================================================
# Stage B - Cell 11: Channel Statistics (Train Only), Training Augmentation, Saved Config
# -----------------------------------------------------------------------------
# How the two pipelines differ:
#   - Classical (PCA + SVM): selected preprocessing -> flatten -> StandardScaler fit
#     on train (Stage C). No augmentation: flipped copies would multiply SVM cost.
#   - Deep (CNN): selected preprocessing -> random augmentation (train only)
#     -> tensor in [0, 1] -> channel-wise normalization with TRAIN mean and std.
# =============================================================================

config_path = PREP_DIR / "preprocessing_config.json"
augment_fig_path = PREP_DIR / "fig7_augmentation_examples.png"

# 1) Channel-wise mean and std of the selected preprocessing, from train only
X_train_prep = apply_variant(X_train_raw, SELECTED_VARIANT)
# Grayscale images have no channel axis, so add one
if X_train_prep.ndim == 3:
    X_train_prep = X_train_prep[..., None]
# cv2.meanStdDev works directly on uint8 data, so no large float copy is created
n_channels = X_train_prep.shape[-1]
mean_255, std_255 = cv2.meanStdDev(X_train_prep.reshape(-1, X_train_prep.shape[2], n_channels))
# Convert from the 0-255 range to the 0-1 range used by the CNN tensors
channel_mean = [float(v) / 255.0 for v in mean_255.ravel()]
channel_std = [float(v) / 255.0 for v in std_255.ravel()]

print("\n" + "=" * 65)
print("TRAIN-ONLY CHANNEL STATISTICS (SCALE 0-1)")
print("=" * 65)
print(f"Mean: {[round(v, 4) for v in channel_mean]}")
print(f"Std : {[round(v, 4) for v in channel_std]}")

# 2) Transforms for the CNN stage
class SelectedPreprocessing:
    """Apply the selected preprocessing to a PIL image."""
    def __call__(self, img: Image.Image) -> Image.Image:
        return Image.fromarray(VARIANTS[SELECTED_VARIANT](np.asarray(img.convert("RGB"))))

class RandomRotate90:
    """Rotate by 0, 90, 180, or 270 degrees (no interpolation, no empty corners)."""
    def __call__(self, img: Image.Image) -> Image.Image:
        return img.rotate(90 * int(torch.randint(0, 4, (1,))))

# Random changes that keep the class the same: satellite patches have no fixed "up"
augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    RandomRotate90(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
])
# Convert to a 0-1 tensor, then normalize each channel with the training statistics
to_normalized_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(channel_mean, channel_std),
])
# Training uses augmentation; validation and test never do
train_transform = transforms.Compose([SelectedPreprocessing(), augmentation, to_normalized_tensor])
eval_transform = transforms.Compose([SelectedPreprocessing(), to_normalized_tensor])  # val & test

# 3) Augmentation examples (training images only)
if FORCE_REGENERATE_PREPROCESSING or not augment_fig_path.exists():
    # Fixed seed, so the example figure is reproducible
    torch.manual_seed(SEED)
    n_aug = 6
    fig, axes = plt.subplots(len(FIGURE_CLASSES), n_aug + 1, figsize=(1.6 * (n_aug + 1), 1.7 * len(FIGURE_CLASSES) + 0.7))
    for row_idx, cls_name in enumerate(FIGURE_CLASSES):
        img = SelectedPreprocessing()(Image.fromarray(X_train_raw[stats_idx[CLASS_TO_IDX[cls_name] * STATS_PER_CLASS]]))
        for col_idx in range(n_aug + 1):
            ax = axes[row_idx, col_idx]
            # First column = original image, the others = random augmented copies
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

# 4) Save the preprocessing contract used by Stages C, D, and E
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
    # Already saved: check that this run matches the saved decision and statistics
    with open(config_path, "r", encoding="utf-8") as f:
        saved_config = json.load(f)
    assert saved_config["selected_variant"] == SELECTED_VARIANT, "Selected preprocessing differs from saved contract!"
    assert saved_config["splits_csv_sha256"] == splits_csv_sha256, "Saved contract belongs to a different split!"
    assert np.allclose(saved_config["channel_mean_train"], channel_mean, atol=1e-4), "Channel mean mismatch!"
    assert np.allclose(saved_config["channel_std_train"], channel_std, atol=1e-4), "Channel std mismatch!"
    print(f"Skipped (already exists, verified): {config_path}")

print("\n" + "=" * 65)
print("STAGE B COMPLETE — READY FOR STAGE C (PCA)")
print("=" * 65)
print(f"Selected preprocessing : {SELECTED_VARIANT}")
print("Transforms for the CNN : train_transform (augmented) | eval_transform (val & test)")
