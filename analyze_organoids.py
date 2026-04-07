import argparse
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import tifffile
from PIL import Image
from skimage import color, filters, morphology

IMG_DIR = os.path.join(os.path.dirname(__file__), "images")
OUT_DIR = os.path.dirname(__file__)

PASSAGES = [1, 3, 5, 7]
CONDITIONS = ["+AK", "-AK"]
REPLICATES = [1, 2]
BORDER_MARGIN = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Measure relative organoid growth from microscopy images.")
    parser.add_argument(
        "--backend",
        choices=["skimage", "sam3"],
        default="skimage",
        help="Segmentation backend to use.",
    )
    parser.add_argument(
        "--sam3-text",
        default="cell",
        help="Open-vocabulary text prompt used for SAM3 semantic segmentation.",
    )
    parser.add_argument(
        "--sam3-model",
        default="sam3.pt",
        help="SAM3 model name or checkpoint path passed to Ultralytics.",
    )
    parser.add_argument(
        "--sam3-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for SAM3 segmentation (0.0–1.0, default: 0.25). "
             "Lower values detect more (possibly noisy) regions; higher values are stricter.",
    )
    parser.add_argument(
        "--output-graph",
        default=None,
        help="Optional output path for the growth graph PNG.",
    )
    parser.add_argument(
        "--save-previews",
        action="store_true",
        help="Save segmentation overlay previews for each image.",
    )
    parser.add_argument(
        "--preview-dir",
        default=None,
        help="Optional directory for preview overlays.",
    )
    parser.add_argument(
        "--cache-file",
        default=None,
        help="Path to JSON cache file for segmentation results. "
             "Defaults to segmentation_cache_<backend>.json in the output directory.",
    )
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Skip segmentation and load areas from the cache file. "
             "Useful for tweaking the graph without re-running segmentation.",
    )
    return parser.parse_args()


def load_image(path):
    img = tifffile.imread(path)
    if img.ndim == 2:
        gray = img.astype(np.float64) / 255.0
        rgb = np.stack([img] * 3, axis=-1)
    else:
        rgb = img[:, :, :3] if img.shape[2] >= 3 else np.repeat(img, 3, axis=2)
        gray = color.rgb2gray(rgb)
    return gray, rgb.astype(np.uint8)


def crop_image(arr, margin=BORDER_MARGIN):
    if margin <= 0:
        return arr
    return arr[margin:-margin, margin:-margin]


def segment_with_skimage(gray):
    """Segment dark organoids on bright background with background correction."""
    cropped = crop_image(gray)
    background = filters.gaussian(cropped, sigma=80)
    corrected = cropped / (background + 1e-10)
    smoothed = filters.gaussian(corrected, sigma=2)
    thresh = filters.threshold_otsu(smoothed)
    binary_foreground = smoothed < thresh
    cleaned = morphology.remove_small_objects(binary_foreground, 200)
    cleaned = morphology.closing(cleaned, morphology.disk(3))
    return cleaned


def build_sam3_predictor(model_name, conf=0.25):
    if not os.path.exists(model_name):
        raise RuntimeError(
            "SAM3 requires a local checkpoint file, but none was found at:\n"
            f"  {model_name}\n"
            "Download a SAM3 checkpoint and pass its path with --sam3-model."
        )

    try:
        import torch
        from ultralytics.models.sam import SAM3SemanticPredictor
    except ImportError as exc:
        raise RuntimeError(
            "SAM3 is not available in the current Python environment. "
            "Install a recent Ultralytics release with SAM3 support, for example:\n"
            '  pip install -U "numpy<2" "ultralytics>=8.3.237"\n'
            "Then re-run with --backend sam3."
        ) from exc

    device = "0" if torch.cuda.is_available() else "cpu"
    overrides = {
        "conf": conf,
        "task": "segment",
        "mode": "predict",
        "model": model_name,
        "device": device,
        "half": bool(torch.cuda.is_available()),
        "save": False,
        "verbose": False,
    }
    return SAM3SemanticPredictor(overrides=overrides)


def segment_with_sam3(rgb, predictor, text_prompt):
    cropped_rgb = crop_image(rgb)
    try:
        predictor.set_image(cropped_rgb)
        results = predictor(text=[text_prompt])
    except Exception as exc:
        raise RuntimeError(f'SAM3 segmentation failed for prompt "{text_prompt}": {exc}') from exc

    if not results:
        return np.zeros(cropped_rgb.shape[:2], dtype=bool)

    result = results[0]
    if getattr(result, "masks", None) is None or result.masks.data is None:
        return np.zeros(cropped_rgb.shape[:2], dtype=bool)

    masks = result.masks.data
    if hasattr(masks, "cpu"):
        masks = masks.cpu().numpy()
    masks = np.asarray(masks)
    if masks.size == 0:
        return np.zeros(cropped_rgb.shape[:2], dtype=bool)
    return np.any(masks > 0, axis=0)


def save_overlay_preview(rgb, mask, out_path):
    overlay = crop_image(rgb).copy()
    overlay[mask, 0] = np.clip(overlay[mask, 0].astype(int) + 100, 0, 255).astype(np.uint8)
    overlay[mask, 1] = (overlay[mask, 1] * 0.5).astype(np.uint8)
    overlay[mask, 2] = (overlay[mask, 2] * 0.5).astype(np.uint8)
    Image.fromarray(overlay).resize((640, 512)).save(out_path)


def find_image_file(passage, condition, replicate):
    """Handle inconsistent capitalization in filenames (e.g. -Ak vs -AK)."""
    pattern = re.compile(
        rf"p{passage}_{re.escape(condition)}_{replicate}\.tif",
        re.IGNORECASE,
    )
    for fname in os.listdir(IMG_DIR):
        if pattern.match(fname):
            return os.path.join(IMG_DIR, fname)
    return None


def default_preview_dir(backend):
    return os.path.join(OUT_DIR, f"segmentation_previews_{backend}")


def default_graph_path(backend):
    if backend == "skimage":
        return os.path.join(OUT_DIR, "organoid_growth.png")
    return os.path.join(OUT_DIR, f"organoid_growth_{backend}.png")


def default_cache_path(backend):
    return os.path.join(OUT_DIR, f"segmentation_cache_{backend}.json")


def save_cache(data, path):
    serializable = {cond: {str(p): vals for p, vals in passages.items()}
                    for cond, passages in data.items()}
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Segmentation cache saved to: {path}")


def load_cache(path):
    with open(path) as f:
        raw = json.load(f)
    data = {cond: {int(p): vals for p, vals in passages.items()}
            for cond, passages in raw.items()}
    print(f"Loaded segmentation cache from: {path}")
    return data


def collect_data(args):
    data = {cond: {p: [] for p in PASSAGES} for cond in CONDITIONS}
    predictor = None

    if args.backend == "sam3":
        predictor = build_sam3_predictor(args.sam3_model, conf=args.sam3_conf)

    preview_dir = args.preview_dir or default_preview_dir(args.backend)
    if args.save_previews:
        os.makedirs(preview_dir, exist_ok=True)

    for cond in CONDITIONS:
        for p in PASSAGES:
            for rep in REPLICATES:
                path = find_image_file(p, cond, rep)
                if path is None:
                    print(f"WARNING: missing image for p{p}_{cond}_{rep}")
                    continue

                gray, rgb = load_image(path)
                if args.backend == "skimage":
                    mask = segment_with_skimage(gray)
                else:
                    mask = segment_with_sam3(rgb, predictor, args.sam3_text)

                area = int(np.sum(mask))
                data[cond][p].append(area)
                print(f"p{p} {cond} rep{rep}: area = {area} px")

                if args.save_previews:
                    out_name = os.path.basename(path).replace(".tif", "_seg.png")
                    save_overlay_preview(rgb, mask, os.path.join(preview_dir, out_name))

    if args.save_previews:
        print(f"\nPreview overlays saved to: {preview_dir}")
    return data


def normalize_to_p1(data):
    """Normalize each condition to its own P1 mean."""
    normalized = {}
    for cond in CONDITIONS:
        p1_mean = np.mean(data[cond][1])
        normalized[cond] = {}
        for p in PASSAGES:
            normalized[cond][p] = [a / p1_mean for a in data[cond][p]]
    return normalized


def plot_graph(norm_data, out_path):
    plt.rcParams["font.family"] = "Times New Roman"

    fig, ax = plt.subplots(figsize=(7, 5))

    style = {
        "+AK": {"color": "#2166ac", "marker": "o", "label": "+Antikörper (Integrin β1)"},
        "-AK": {"color": "#b2182b", "marker": "s", "label": "−Antikörper (Kontrolle)"},
    }

    for cond in CONDITIONS:
        means = [np.mean(norm_data[cond][p]) for p in PASSAGES]
        sds = [np.std(norm_data[cond][p], ddof=0) for p in PASSAGES]
        s = style[cond]
        ax.errorbar(
            PASSAGES,
            means,
            yerr=sds,
            fmt=f"{s['marker']}-",
            color=s["color"],
            capsize=5,
            capthick=1.5,
            linewidth=2,
            markersize=8,
            label=s["label"],
            elinewidth=1.5,
        )

    ax.set_xlabel("Passage", fontsize=13)
    ax.set_ylabel("Relative Organoidfläche\n(normiert auf Passage 1)", fontsize=13)
    ax.set_title(
        "Organoidwachstum unter Integrin-\u03b21-Konditionierung",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xticks(PASSAGES)
    ax.set_xticklabels([f"P{p}" for p in PASSAGES], fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        framealpha=0.9,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 8)
    ax.set_ylim(bottom=0.5)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nGraph saved to: {out_path}")
    plt.close()
    return out_path


def main():
    args = parse_args()
    out_graph = args.output_graph or default_graph_path(args.backend)
    cache_path = args.cache_file or default_cache_path(args.backend)

    print(f"=== Organoid Area Measurement ({args.backend}) ===\n")

    if args.from_cache:
        if not os.path.exists(cache_path):
            print(f"ERROR: cache file not found: {cache_path}", file=sys.stderr)
            sys.exit(1)
        raw_data = load_cache(cache_path)
    else:
        if args.backend == "sam3":
            print(f'Using SAM3 open-vocabulary prompt: "{args.sam3_text}"\n')
        raw_data = collect_data(args)
        save_cache(raw_data, cache_path)

    print("\n=== Raw area values (pixels) ===")
    for cond in CONDITIONS:
        for p in PASSAGES:
            vals = raw_data[cond][p]
            print(f"  {cond} P{p}: {vals}  mean={np.mean(vals):.0f}")

    norm_data = normalize_to_p1(raw_data)

    print("\n=== Normalized values (relative to P1) ===")
    for cond in CONDITIONS:
        for p in PASSAGES:
            vals = norm_data[cond][p]
            print(
                f"  {cond} P{p}: {[f'{v:.3f}' for v in vals]}  "
                f"mean={np.mean(vals):.3f} ± {np.std(vals, ddof=0):.3f}"
            )

    plot_graph(norm_data, out_graph)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
