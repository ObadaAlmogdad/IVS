"""
===============================================================================
SVU — MSAI | Course: WVS — Intelligent Vision Systems (S26)
Stage C: Dimensionality Reduction via PCA (Strict Fit-on-Train Protocol)
Dataset: EuroSAT (RGB) — 10 LULC classes, 64x64 Sentinel-2 patches
File   : stage_c_pca.py
===============================================================================
"""

# #############################################################################
#                                   STAGE C
#                       DIMENSIONALITY REDUCTION VIA PCA
# -----------------------------------------------------------------------------
#   Cell 12 : Setup, Scaler & PCA (Fit on Train Only)
#   Cell 13 : Explained Variance
#   Cell 14 : Reconstruction Error (Validation Split)
#   Cell 15 : Visual Reconstruction Artifacts
#   Cell 16 : Choosing k (Validation Split)
#   Cell 17 : Save PCA Features & Config
# #############################################################################

# %% [Stage C - Cell 12] Setup, Scaler & PCA (Fit on Train Only)
# =============================================================================
# Stage C - Cell 12: Setup, Scaler & PCA (Fit on Train Only)
# -----------------------------------------------------------------------------
#   - Run Cells 1-3 and Cell 6 first
# =============================================================================

# -------------------------
# Stage C Control Flags
# -------------------------
FORCE_REGENERATE_PCA = False  # Set True once to regenerate the outputs

COMPONENTS_KEPT = 500
VARIANCE_THRESHOLDS = [0.90, 0.95]
FIXED_K = 50

PCA_DIR = ARTIFACTS_DIR / "pca"
PCA_DIR.mkdir(parents=True, exist_ok=True)
pca_model_path = PCA_DIR / "pca_model.npz"

# -------------------------
# 1) Input Images
# -------------------------
with open(ARTIFACTS_DIR / "preprocessing" / "preprocessing_config.json", "r", encoding="utf-8") as f:
    prep_config = json.load(f)
assert prep_config["splits_csv_sha256"] == splits_csv_sha256, "Stage B contract belongs to a different split!"

X_train_img = apply_variant(X_train_raw, prep_config["selected_variant"])
X_val_img = apply_variant(X_val_raw, prep_config["selected_variant"])
IMAGE_SHAPE = X_train_img.shape[1:]
N_FEATURES = int(np.prod(IMAGE_SHAPE))

def vectorize(images: np.ndarray) -> np.ndarray:
    return images.reshape(len(images), -1).astype(np.float32)

# -------------------------
# 2) Fit Scaler & PCA on Train
# -------------------------
if FORCE_REGENERATE_PCA or not pca_model_path.exists():
    t0 = time.perf_counter()
    scaler = StandardScaler(copy=False)
    X_train_scaled = scaler.fit_transform(vectorize(X_train_img))
    pca = PCA(n_components=None, svd_solver="covariance_eigh", copy=False)
    pca.fit(X_train_scaled)
    pca_model = {
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "pca_mean": pca.mean_.astype(np.float32),
        "components": pca.components_[:COMPONENTS_KEPT].astype(np.float32),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float64),
        "n_train_images": len(X_train_scaled),
        "fit_seconds": time.perf_counter() - t0,
        "splits_csv_sha256": splits_csv_sha256,
    }
    del X_train_scaled, scaler, pca
    np.savez(pca_model_path, **pca_model)
    print(f"Saved: {pca_model_path}")
else:
    with np.load(pca_model_path) as saved_model:
        pca_model = {key: saved_model[key] for key in saved_model.files}
    assert str(pca_model["splits_csv_sha256"]) == splits_csv_sha256, "Saved PCA belongs to a different split!"
    assert pca_model["components"].shape == (COMPONENTS_KEPT, N_FEATURES), "Saved PCA has a different size!"
    print(f"Skipped (already exists, verified): {pca_model_path}")

# -------------------------
# 3) Helper Functions
# -------------------------
def pca_transform(images: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    features = []
    for start in range(0, len(images), batch_size):
        scaled = (vectorize(images[start:start + batch_size]) - pca_model["scaler_mean"]) / pca_model["scaler_scale"]
        features.append((scaled - pca_model["pca_mean"]) @ pca_model["components"].T)
    return np.concatenate(features)

def pca_reconstruct(features: np.ndarray, k: int) -> np.ndarray:
    scaled = features[:, :k] @ pca_model["components"][:k] + pca_model["pca_mean"]
    pixels = scaled * pca_model["scaler_scale"] + pca_model["scaler_mean"]
    return np.clip(pixels, 0, 255).reshape(-1, *IMAGE_SHAPE)

def show_saved_figure(path: Path):
    with Image.open(path) as im:
        im.thumbnail((1100, 1100))
        display(im)
    print(f"Skipped (already exists): {path}")

# -------------------------
# 4) Transform Train & Validation
# -------------------------
Z_train = pca_transform(X_train_img)
Z_val = pca_transform(X_val_img)

print("\n" + "=" * 65)
print("STAGE C SETUP")
print("=" * 65)
print(f"PCA_DIR       : {PCA_DIR}")
print(f"Preprocessing : {prep_config['selected_variant']} {IMAGE_SHAPE} -> {N_FEATURES} values per image")
print(f"Fitted on     : {int(pca_model['n_train_images'])} training images only")
print(f"Fit time      : {float(pca_model['fit_seconds']):.0f} s (scaler + PCA)")
print(f"Z_train, Z_val: {Z_train.shape}, {Z_val.shape}")
print("Test split    : NOT loaded in Stage C")


# %% [Stage C - Cell 13] Explained Variance
# =============================================================================
# Stage C - Cell 13: Explained Variance
# =============================================================================

variance_csv = PCA_DIR / "explained_variance.csv"
variance_table_csv = PCA_DIR / "variance_summary.csv"
variance_fig_path = PCA_DIR / "fig8_explained_variance.png"
components_fig_path = PCA_DIR / "fig9_principal_components.png"

# 1) Cumulative variance
variance_ratio = pca_model["explained_variance_ratio"]
cumulative_variance = np.cumsum(variance_ratio)

def smallest_k(threshold: float) -> int:
    return int(np.searchsorted(cumulative_variance, threshold) + 1)

# 2) Candidate values of k
K_CANDIDATES = {f"Fixed budget (k={FIXED_K})": FIXED_K}
for threshold in VARIANCE_THRESHOLDS:
    K_CANDIDATES[f"{threshold:.0%} variance (k={smallest_k(threshold)})"] = smallest_k(threshold)
assert max(K_CANDIDATES.values()) <= COMPONENTS_KEPT, "Increase COMPONENTS_KEPT!"

# 3) Variance captured on validation
X_val_energy = sum(
    float((((vectorize(X_val_img[i:i + 1000]) - pca_model["scaler_mean"]) / pca_model["scaler_scale"]) ** 2).sum())
    for i in range(0, len(X_val_img), 1000)
)
val_captured = np.cumsum((Z_val.astype(np.float64) ** 2).sum(axis=0)) / X_val_energy

# 4) Summary table
variance_rows = []
for k in sorted({1, 2, 3, 10, *K_CANDIDATES.values(), COMPONENTS_KEPT, smallest_k(0.99)}):
    variance_rows.append({
        "k": k,
        "cumulative_variance_train": round(cumulative_variance[k - 1], 4),
        "captured_variance_val": round(val_captured[k - 1], 4) if k <= COMPONENTS_KEPT else np.nan,
        "compression": f"{N_FEATURES / k:.0f}:1",
    })
variance_table = pd.DataFrame(variance_rows)

print("\n" + "=" * 65)
print("EXPLAINED VARIANCE (PCA FITTED ON TRAIN ONLY)")
print("=" * 65)
print(variance_table.to_string(index=False))
print(f"\nCandidates for k: {K_CANDIDATES}")

# 5) Save tables
if FORCE_REGENERATE_PCA or not variance_table_csv.exists():
    variance_table.to_csv(variance_table_csv, index=False)
    pd.DataFrame({
        "component": np.arange(1, len(variance_ratio) + 1),
        "explained_variance_ratio": variance_ratio,
        "cumulative_variance": cumulative_variance,
    }).to_csv(variance_csv, index=False)
    print(f"Saved: {variance_table_csv}")
    print(f"Saved: {variance_csv}")
else:
    print(f"Skipped (already exists): {variance_table_csv}")
    print(f"Skipped (already exists): {variance_csv}")

CANDIDATE_COLORS = dict(zip(K_CANDIDATES, ["#2ca02c", "#ff7f0e", "#d62728"]))

# 6) Figure 8: explained variance
if FORCE_REGENERATE_PCA or not variance_fig_path.exists():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    component_no = np.arange(1, len(variance_ratio) + 1)
    axes[0].plot(component_no[:COMPONENTS_KEPT], variance_ratio[:COMPONENTS_KEPT], color="#1f77b4", linewidth=1.8)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Explained Variance Ratio per Component", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xlabel("Component number (log scale)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Explained variance ratio (log scale)", fontsize=10.5, fontweight="bold")
    axes[1].plot(component_no, cumulative_variance, color="#1f77b4", linewidth=1.8)
    for name, k in K_CANDIDATES.items():
        axes[1].axvline(k, color=CANDIDATE_COLORS[name], linestyle="--", linewidth=1.2)
        axes[1].plot(k, cumulative_variance[k - 1], "o", color=CANDIDATE_COLORS[name],
                     label=f"{name}: {cumulative_variance[k - 1]:.1%}")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_title("Cumulative Explained Variance", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xlabel("Number of components k (log scale)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Cumulative variance", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True, fontsize=9)
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(variance_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {variance_fig_path}")
else:
    show_saved_figure(variance_fig_path)

# 7) Figure 9: principal components
if FORCE_REGENERATE_PCA or not components_fig_path.exists():
    shown = [1, 2, 3, 4, 5, 6, 10, 20, 50, 100, 200, COMPONENTS_KEPT]
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.4))
    for ax, number in zip(axes.ravel(), shown):
        component = pca_model["components"][number - 1].reshape(IMAGE_SHAPE)
        ax.imshow(0.5 + component / (2 * np.abs(component).max()), cmap="gray")
        ax.set_title(f"PC {number} ({variance_ratio[number - 1]:.2%})", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Principal Components as Images (Share of Variance)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(components_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {components_fig_path}")
else:
    show_saved_figure(components_fig_path)


# %% [Stage C - Cell 14] Reconstruction Error (Validation Split)
# =============================================================================
# Stage C - Cell 14: Reconstruction Error (Validation Split)
# =============================================================================

reconstruction_csv = PCA_DIR / "reconstruction_error.csv"
class_error_csv = PCA_DIR / "reconstruction_by_class.csv"
reconstruction_fig_path = PCA_DIR / "fig10_reconstruction_error.png"

# 1) Values of k
RECON_K = sorted({0, 10, 25, 100, 250, COMPONENTS_KEPT, *K_CANDIDATES.values()})

# 2) Spatial-frequency bands
FREQ_BANDS = {"1-4": (0.5, 4.5), "5-10": (4.5, 10.5), "11-20": (10.5, 20.5), "above 20": (20.5, 99)}
freq = np.fft.fftfreq(IMAGE_SIZE) * IMAGE_SIZE
freq_radius = np.hypot(freq[:, None], freq[None, :])
border_window = np.outer(np.hanning(IMAGE_SIZE), np.hanning(IMAGE_SIZE)).astype(np.float32)

def to_luminance(images: np.ndarray) -> np.ndarray:
    gray = images @ np.array([0.299, 0.587, 0.114], dtype=np.float32) if images.ndim == 4 else images
    return gray.astype(np.float32) / 255.0

def edge_strength(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx**2 + gy**2).mean())

def band_energy(gray: np.ndarray) -> np.ndarray:
    pattern = (gray - gray.mean(axis=(1, 2), keepdims=True)) * border_window
    power = (np.abs(np.fft.fft2(pattern)) ** 2).sum(axis=0)
    return np.array([power[(freq_radius >= low) & (freq_radius < high)].sum() for low, high in FREQ_BANDS.values()])

# 3) Compare original & reconstruction
def measure_reconstruction(images: np.ndarray, features: np.ndarray, k: int, batch_size: int = 450) -> dict:
    mse, edges_original, edges_kept = [], [], []
    energy_original, energy_lost = np.zeros(len(FREQ_BANDS)), np.zeros(len(FREQ_BANDS))
    for start in range(0, len(images), batch_size):
        original = images[start:start + batch_size].astype(np.float32)
        restored = pca_reconstruct(features[start:start + batch_size], k)
        mse.append((((original - restored) / 255.0) ** 2).reshape(len(original), -1).mean(axis=1))
        gray_original, gray_restored = to_luminance(original), to_luminance(restored)
        edges_original += [edge_strength(g) for g in gray_original]
        edges_kept += [edge_strength(g) for g in gray_restored]
        energy_original += band_energy(gray_original)
        energy_lost += band_energy(gray_original - gray_restored)
    mse = np.concatenate(mse).astype(np.float64)
    return {
        "mse": mse,
        "psnr": 10 * np.log10(1.0 / mse),
        "edge_ratio": np.mean(edges_kept) / np.mean(edges_original),
        "band_kept": 1 - energy_lost / energy_original,
    }

recon = {k: measure_reconstruction(X_val_img, Z_val, k) for k in tqdm(RECON_K, desc="Reconstruction")}

# 4) Summary table
reconstruction_table = pd.DataFrame([
    {
        "k": k,
        "mse_mean": r["mse"].mean(),
        "psnr_mean_db": r["psnr"].mean(),
        "psnr_std_db": r["psnr"].std(),
        "edge_ratio": r["edge_ratio"],
        **{f"kept_{band}": value for band, value in zip(FREQ_BANDS, r["band_kept"])},
    }
    for k, r in recon.items()
]).round({"mse_mean": 6, "psnr_mean_db": 2, "psnr_std_db": 2, "edge_ratio": 3, **{f"kept_{b}": 3 for b in FREQ_BANDS}})

print("\n" + "=" * 65)
print(f"RECONSTRUCTION ERROR ({len(X_val_img)} VALIDATION IMAGES)")
print("=" * 65)
print(reconstruction_table.to_string(index=False))

# 5) PSNR per class
class_error = pd.DataFrame(
    {
        f"psnr_k{k}": [recon[k]["psnr"][y_val == c].mean() for c in range(len(CLASS_NAMES))]
        for k in K_CANDIDATES.values()
    },
    index=pd.Index(CLASS_NAMES, name="class_name"),
).round(2).sort_values(f"psnr_k{max(K_CANDIDATES.values())}")

print("\nMean PSNR per class in dB (hardest class first):")
print(class_error.to_string())

# 6) Save tables
for table, path, keep_index in [(reconstruction_table, reconstruction_csv, False), (class_error, class_error_csv, True)]:
    if FORCE_REGENERATE_PCA or not path.exists():
        table.to_csv(path, index=keep_index)
        print(f"Saved: {path}")
    else:
        print(f"Skipped (already exists): {path}")

# 7) Figure 10: reconstruction error
if FORCE_REGENERATE_PCA or not reconstruction_fig_path.exists():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    curve = reconstruction_table[reconstruction_table["k"] > 0]
    axes[0].errorbar(curve["k"], curve["psnr_mean_db"], yerr=curve["psnr_std_db"], fmt="-o", capsize=3,
                     color="#1f77b4", linewidth=1.8)
    for name, k in K_CANDIDATES.items():
        axes[0].axvline(k, color=CANDIDATE_COLORS[name], linestyle="--", linewidth=1.2, label=name)
    axes[0].set_title("Reconstruction Quality (Validation Split)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xlabel("Number of components k", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("PSNR in dB (mean ± std over images)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True, fontsize=9)
    bar_width = 0.26
    for idx, (name, k) in enumerate(K_CANDIDATES.items()):
        positions = np.arange(len(FREQ_BANDS)) + (idx - 1) * bar_width
        axes[1].bar(positions, recon[k]["band_kept"], bar_width, color=CANDIDATE_COLORS[name],
                    edgecolor="white", linewidth=0.6, label=name)
        for x, value in zip(positions, recon[k]["band_kept"]):
            axes[1].text(x, max(value, 0) + 0.015, f"{value:.0%}", ha="center", fontsize=8)
    axes[1].set_xticks(np.arange(len(FREQ_BANDS)), list(FREQ_BANDS))
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Image Energy Kept per Spatial-Frequency Band", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xlabel("Spatial frequency (cycles per image)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Share of energy kept", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(reconstruction_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {reconstruction_fig_path}")
else:
    show_saved_figure(reconstruction_fig_path)


# %% [Stage C - Cell 15] Visual Reconstruction Artifacts
# =============================================================================
# Stage C - Cell 15: Visual Reconstruction Artifacts
# =============================================================================

artifacts_fig_path = PCA_DIR / "fig11_reconstruction_artifacts.png"

K_FIXED, K_90, K_95 = K_CANDIDATES.values()

# 1) Median-PSNR image of each class
def median_image_index(cls_name: str) -> int:
    class_idx = np.flatnonzero(y_val == CLASS_TO_IDX[cls_name])
    order = np.argsort(recon[K_90]["psnr"][class_idx])
    return int(class_idx[order[len(order) // 2]])

EXAMPLE_CLASSES = ["Forest", "Highway", "Industrial", "River", "SeaLake"]
example_idx = {cls_name: median_image_index(cls_name) for cls_name in EXAMPLE_CLASSES}

print("\n" + "=" * 65)
print("EXAMPLE IMAGES (MEDIAN PSNR OF THEIR CLASS)")
print("=" * 65)
for cls_name, i in example_idx.items():
    print(f"{cls_name:<11}: " + " | ".join(f"k={k}: {recon[k]['psnr'][i]:.1f} dB" for k in K_CANDIDATES.values()))

# 2) Figure 11: original vs. reconstructed
ERROR_MAX = 60
if FORCE_REGENERATE_PCA or not artifacts_fig_path.exists():
    column_names = ["Original", "k = 10", *[f"k = {k}" for k in K_CANDIDATES.values()],
                    f"Error, k = {K_90}", f"Error, k = {K_95}"]
    fig, axes = plt.subplots(
        len(example_idx), len(column_names), figsize=(1.75 * len(column_names), 1.85 * len(example_idx) + 0.8)
    )
    for row_idx, (cls_name, i) in enumerate(example_idx.items()):
        original = X_val_img[i].astype(np.float32)
        restored = {k: pca_reconstruct(Z_val[i:i + 1], k)[0] for k in [10, *K_CANDIDATES.values()]}
        errors = [
            np.abs(original - restored[k]).reshape(IMAGE_SIZE, IMAGE_SIZE, -1).mean(axis=2) for k in (K_90, K_95)
        ]
        for col_idx, panel in enumerate([original, *restored.values(), *errors]):
            ax = axes[row_idx, col_idx]
            if col_idx < len(column_names) - 2:
                ax.imshow(panel.round().astype(np.uint8), cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(panel, cmap="magma", vmin=0, vmax=ERROR_MAX)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(column_names[col_idx], fontsize=9, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls_name, fontsize=9, fontweight="bold")
    fig.suptitle("PCA Reconstruction of Held-Out Validation Images", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(artifacts_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {artifacts_fig_path}")
else:
    show_saved_figure(artifacts_fig_path)


# %% [Stage C - Cell 16] Choosing k (Validation Split)
# =============================================================================
# Stage C - Cell 16: Choosing k (Validation Split)
# -----------------------------------------------------------------------------
#   - Proxies: RBF & linear SVM (fixed settings)
#   - Decision rule: smallest k within MIN_PRACTICAL_GAIN of the best, for both kernels
# =============================================================================

selection_runs_csv = PCA_DIR / "k_selection_runs.csv"
selection_csv = PCA_DIR / "k_selection.csv"
selection_fig_path = PCA_DIR / "fig12_k_selection.png"

LINEAR_SVM_C = 0.001
PROXY_MODELS = {
    "RBF": lambda: SVC(kernel="rbf", C=ABLATION_SVM_C, gamma="scale"),
    "Linear": lambda: SVC(kernel="linear", C=LINEAR_SVM_C),
}

# 1) Train & score the proxies
if FORCE_REGENERATE_PCA or not selection_runs_csv.exists():
    run_rows = []
    for seed in tqdm(ABLATION_SEEDS, desc="Training subsets"):
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=ABLATION_TRAIN_SIZE, random_state=seed)
        subset_idx = next(splitter.split(np.zeros(len(y_train)), y_train))[0]
        for kernel, make_model in PROXY_MODELS.items():
            for name, k in K_CANDIDATES.items():
                t0 = time.perf_counter()
                model = make_model().fit(Z_train[subset_idx, :k], y_train[subset_idx])
                fit_seconds = time.perf_counter() - t0
                t0 = time.perf_counter()
                y_pred = model.predict(Z_val[:, :k])
                run_rows.append({
                    "candidate": name, "k": k, "kernel": kernel, "seed": seed,
                    "macro_f1": f1_score(y_val, y_pred, average="macro"),
                    "accuracy": accuracy_score(y_val, y_pred),
                    "fit_seconds": fit_seconds,
                    "predict_ms_per_image": (time.perf_counter() - t0) / len(y_val) * 1000,
                })
    selection_runs = pd.DataFrame(run_rows)
    selection_runs.to_csv(selection_runs_csv, index=False)
    print(f"Saved: {selection_runs_csv}")
else:
    selection_runs = pd.read_csv(selection_runs_csv)
    print(f"Skipped (already exists): {selection_runs_csv}")

# 2) Summarize results
selection_table = selection_runs.groupby(["kernel", "k"]).agg(
    macro_f1_mean=("macro_f1", "mean"),
    macro_f1_std=("macro_f1", "std"),
    accuracy=("accuracy", "mean"),
    fit_seconds=("fit_seconds", "mean"),
    predict_ms_per_image=("predict_ms_per_image", "mean"),
).reset_index()
best_f1 = selection_table.groupby("kernel")["macro_f1_mean"].transform("max")
selection_table["gap_to_best"] = best_f1 - selection_table["macro_f1_mean"]
selection_table["within_margin"] = selection_table["gap_to_best"] <= MIN_PRACTICAL_GAIN

# 3) Apply decision rule
within_both = selection_table.groupby("k")["within_margin"].all()
SELECTED_K = int(within_both[within_both].index.min()) if within_both.any() else max(K_CANDIDATES.values())

print("\n" + "=" * 65)
print("CHOICE OF k (VALIDATION SPLIT, FIXED PROXY SVMs)")
print("=" * 65)
print(selection_table.round(4).to_string(index=False))
print(f"\nSelected k: {SELECTED_K} ({cumulative_variance[SELECTED_K - 1]:.1%} of the training variance)")

# 4) Save table
if FORCE_REGENERATE_PCA or not selection_csv.exists():
    selection_table.round(4).to_csv(selection_csv, index=False)
    print(f"Saved: {selection_csv}")
else:
    print(f"Skipped (already exists): {selection_csv}")

# 5) Figure 12: Macro-F1 per k
if FORCE_REGENERATE_PCA or not selection_fig_path.exists():
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bar_width = 0.36
    for idx, (kernel, color) in enumerate([("RBF", "#1f77b4"), ("Linear", "#ff7f0e")]):
        rows = selection_table[selection_table["kernel"] == kernel].sort_values("k")
        positions = np.arange(len(rows)) + (idx - 0.5) * bar_width
        ax.bar(positions, rows["macro_f1_mean"], bar_width, yerr=rows["macro_f1_std"], capsize=3,
               color=color, edgecolor="white", linewidth=0.6, label=f"{kernel} SVM")
        for x, mean in zip(positions, rows["macro_f1_mean"]):
            ax.text(x, 0.015, f"{mean:.3f}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(len(K_CANDIDATES)), sorted(K_CANDIDATES, key=K_CANDIDATES.get))
    ax.set_ylim(0, selection_table["macro_f1_mean"].max() * 1.2)
    ax.set_title("Effect of k on Classification (Proxy SVMs, Validation Split)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Macro-F1 (mean ± std over 3 training subsets)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(selection_fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Saved: {selection_fig_path}")
else:
    show_saved_figure(selection_fig_path)


# %% [Stage C - Cell 17] Save PCA Features & Config
# =============================================================================
# Stage C - Cell 17: Save PCA Features & Config
# =============================================================================

features_path = PCA_DIR / "pca_features.npz"
pca_config_path = PCA_DIR / "pca_config.json"

# 1) Save features
if FORCE_REGENERATE_PCA or not features_path.exists():
    np.savez(features_path, Z_train=Z_train, Z_val=Z_val, y_train=y_train, y_val=y_val)
    print(f"Saved: {features_path}")
else:
    print(f"Skipped (already exists): {features_path}")

# 2) Save config
pca_config = {
    "selected_k": SELECTED_K,
    "cumulative_variance_at_selected_k": float(cumulative_variance[SELECTED_K - 1]),
    "candidates": K_CANDIDATES,
    "components_kept": COMPONENTS_KEPT,
    "input_features": N_FEATURES,
    "preprocessing": prep_config["selected_variant"],
    "fitted_on": f"training split only ({int(pca_model['n_train_images'])} images)",
    "scaler": "StandardScaler (one mean and std per pixel and channel)",
    "pca_solver": "covariance_eigh (exact)",
    "selection_protocol": {
        "scored_on": "validation split",
        "rule": "smallest k within the margin of the best candidate for both kernels",
        "margin_macro_f1": MIN_PRACTICAL_GAIN,
        "train_subset_size": ABLATION_TRAIN_SIZE,
        "seeds": ABLATION_SEEDS,
        "rbf_svm": {"C": ABLATION_SVM_C, "gamma": "scale"},
        "linear_svm": {"C": LINEAR_SVM_C},
    },
    "splits_csv_sha256": splits_csv_sha256,
    "random_seed": SEED,
}

if FORCE_REGENERATE_PCA or not pca_config_path.exists():
    with open(pca_config_path, "w", encoding="utf-8") as f:
        json.dump(pca_config, f, indent=2)
    print(f"Saved PCA contract to: {pca_config_path}")
else:
    with open(pca_config_path, "r", encoding="utf-8") as f:
        saved_config = json.load(f)
    assert saved_config["selected_k"] == SELECTED_K, "Selected k differs from saved contract!"
    assert saved_config["splits_csv_sha256"] == splits_csv_sha256, "Saved contract belongs to a different split!"
    print(f"Skipped (already exists, verified): {pca_config_path}")

print("\n" + "=" * 65)
print("FINAL PCA CONFIGURATION")
print("=" * 65)
print(f"Selected k     : {SELECTED_K} of {N_FEATURES} values ({cumulative_variance[SELECTED_K - 1]:.1%} variance)")
