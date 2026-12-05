# CV-Project

Segmentation + monocular depth -> scene understanding pipeline for driving
scenes. See `prompts/01_architecture_specification.md` for the full design.

## Project layout

- `configs/` — YAML configuration groups (`unet`, `midas`, `pipeline`).
- `utils/` — config loading, seeding, logging, device selection.
- `preprocessing/` — dataset loaders and shared transforms.
- `tests/` — pytest suite with synthetic fixtures (no dataset downloads needed).
- `prompts/` — step-by-step task briefs and the architecture specification.

## Datasets

Loaders never pair images by sorted lists; pairs are matched by the *stem* of
the file name and validated, so mispairs are impossible.

### Cityscapes (`preprocessing/cityscapes.py`)

Expected layout — either the official split layout or a flat one:

```
data/cityscapes/
  leftImg8bit/{train,val,test}/{city}/{id}_leftImg8bit.png   # official
  gtFine/    {train,val,test}/{city}/{id}_gtFine_labelIds.png
  # or flat:
  images/{id}_leftImg8bit.png
  labels/{id}_gtFine_labelIds.png
```

- Label PNGs are raw `labelIds` (0..33), remapped to trainId space
  (0..18, 255 = ignore) with the official lookup table from the Cityscapes
  scripts — see the `CITYSCAPES_LABEL_ID_TO_TRAIN_ID` dict.
- Labels are resized with nearest-neighbour interpolation only.
- A sample is `{image, label, image_path, label_path}`; `label`/`label_path`
  are `None` when `require_labels=False`.
- Missing labels honour `missing_policy` (`error` or `skip`).

### KITTI depth (`preprocessing/kitti.py`)

Expected layout (flat sibling directories plus optional split files):

```
data/kitti/
  images/{stem}.png
  depth/{stem}.png              # 16-bit, values in millimetres
  splits/{train,val,test}.txt   # optional; one stem per line
```

- Depth is converted to float32 metres (`value / scale_mm`, default 1000).
- Depth `0` means invalid; the sample carries `valid_mask = depth > 0`.
  `depth_cap_m` flags pixels beyond a distance as invalid.
- Depth resizing is bilinear and the valid mask is recomputed afterwards, so
  interpolation never leaks into invalid pixels.
- A split file may list bare stems, relative paths, or `scene/frame` style
  listings; identical resolution by stem. Without a split file every stem
  present in both directories is used.

### Development mode

`max_samples` limits the number of pairs loaded (`null` = full dataset). The
same loader serves both development runs (e.g. `10`) and full training.

## Setup & Tests

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
```

## Interactive Web Demo (Gradio Dashboard)

Launch the interactive dashboard (`app.py`) with BEV radar map, safety corridor
alerts, live colormap/alpha sliders, OOD street-scene validation, and downloadable
PDF safety reports:

```bash
.venv/Scripts/python.exe app.py
```

For quick offline smoke-testing without a trained Cityscapes checkpoint, you can
generate an untrained placeholder U-Net checkpoint (for smoke tests only —
predictions will not be accurate until trained):

```bash
.venv/Scripts/python.exe scripts/setup_checkpoints.py --init-unet
```

## Single-image CLI (Step 11)

```bash
.venv/Scripts/python.exe main.py --image data/pipeline/images/pipeline_demo_001.png \
    --unet-checkpoint checkpoints/unet_cityscapes.pth \
    --midas-weights checkpoints/dpt_large_384.pt
```

## Full-pipeline evaluation (Step 15)

Evaluates the combined U-Net + MiDaS pipeline on standalone street images
(same RGB image → segmentation → depth → fusion → scene analysis → difficulty
score). See `docs/15-pipeline-evaluation.md` for the full documentation.

```bash
# 2-image smoke test
.venv/Scripts/python.exe -m evaluation.evaluate_pipeline \
    --input-dir data/pipeline/images \
    --limit 2 --save-visualizations --device auto
```

## Custom Image Fusion Demo (Step 17 + ADAS Demo Extensions)

Run the full scene-understanding pipeline on your own street images —
no path per image, no annotations, no ground truth required.

1. Put street-scene images into the fixed input folder:

   ```
   data/pipeline/images/
   ├── street1.jpg
   └── street2.png
   ```

   Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tiff`.

2. Process every discovered image:

   ```bash
   .venv/Scripts/python.exe main.py --input-dir data/pipeline/images
   ```

3. Quick test against a single image (optional):

   ```bash
   .venv/Scripts/python.exe main.py --input-dir data/pipeline/images --limit 1
   ```

4. Results are saved to `outputs/custom/` (6 core coursework outputs + 3 ADAS demo extensions):

   ```
   outputs/custom/
   ├── street1_original.png
   ├── street1_segmentation.png
   ├── street1_depth.png
   ├── street1_fusion.png
   ├── street1_overview.png
   ├── street1_scene_report.json
   ├── street1_collision_alert.png   # demo safety corridor & obstacle overlay
   ├── street1_bev_map.png           # demo top-down Bird's Eye View radar
   └── street1_safety_report.pdf     # demo PDF inspection report
   ```

The pipeline uses the project checkpoints
(`checkpoints/unet_cityscapes.pth` for segmentation,
`checkpoints/dpt_large_384.pt` for depth) and never downloads or retrains
anything. The exact same RGB image feeds both models. The demo is inference
only: it does not require Cityscapes labels, KITTI depth, masks or
annotations, and it never computes supervised evaluation metrics.

Raw MiDaS depth is always reported as **relative inverse depth**
(`larger = closer`), never as metric depth in meters. Approximate metric
distances in the interactive dashboard, BEV map, safety alerts, and PDF report
come from a ground-plane geometric demo heuristic (`MetricDepthCalibrator`),
not from raw MiDaS outputs or vehicle control sensors. The difficulty score is
a heuristic (`easy` / `medium` / `hard`), not a ground-truth label.

Optional flags: `--device auto|cpu|cuda`, `--output-dir PATH`,
`--no-visualization` (still writes the scene-report JSON).