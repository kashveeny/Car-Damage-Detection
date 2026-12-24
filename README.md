# Car Damage Detection with YOLO11 (CarDD)

Detects damage on car photos and reports, for each damage, a **bounding box**, the **damage type** (dent, scratch, crack, glass shatter, lamp broken, tire flat) and an **estimated severity** (minor / moderate / severe).

The project does four things:

1. Trains a YOLO11s detector on the CarDD dataset using **transfer learning** from COCO-pretrained weights, and compares a frozen backbone with full fine-tuning.
2. Tests **class-balancing augmentation** to reduce the imbalance between common and rare damage types.
3. Adds a **severity step** built from classical OpenCV techniques (Gaussian blur, thresholding, morphological operations, contours), because CarDD has no severity labels.
4. Evaluates everything on a held-out test set, including a confusion matrix, failure examples and a separate evaluation of the severity step.

![Pipeline overview](results/pipeline_overview.png)

## Table of contents

1. [Repository contents](#1-repository-contents)
2. [Requirements](#2-requirements)
3. [Step-by-step: how to reproduce the results](#3-step-by-step-how-to-reproduce-the-results)
4. [What each part of the notebook does](#4-what-each-part-of-the-notebook-does)
5. [Settings you can change](#5-settings-you-can-change)
6. [Expected results](#6-expected-results)
7. [Try the model on your own photo](#7-try-the-model-on-your-own-photo)
8. [How the method works](#8-how-the-method-works)
9. [Troubleshooting](#9-troubleshooting)
10. [Limitations](#10-limitations)
11. [Acknowledgements and disclaimer](#11-acknowledgements-and-disclaimer)

## 1. Repository contents

```
.
├── CarDamageDetectionFinalModel.ipynb   full pipeline, with saved outputs
├── models/
│   └── best.pt                          final model (full fine-tuning), about 20 MB
├── results/                             figures used in this README
├── requirements.txt                     Python packages
└── README.md
```

The **dataset** and the **training runs** are not included (too large, and CarDD has its own terms of use). Steps 3 and 4 below show how to get the dataset and recreate the runs.

## 2. Requirements

| Item | What we used | Notes |
|---|---|---|
| Python | 3.12 | other recent 3.x versions will probably work, but only 3.12 was tested |
| GPU | NVIDIA RTX 2050, 4 GB | an NVIDIA GPU is strongly recommended. On a CPU, one epoch takes tens of minutes |
| PyTorch | 2.14 with CUDA 12.6 | must be the **CUDA build** to use the GPU |
| Packages | `ultralytics`, `opencv-python`, `pandas`, `matplotlib`, `ipykernel`, `ipython` | see `requirements.txt` |
| Disk space | several GB free | for the converted dataset, augmented images and training runs |
| Internet | needed on the first run | Ultralytics downloads the COCO-pretrained `yolo11s.pt` weights (about 18 MB) |
| Time | several hours for all three training runs on an RTX 2050 | a faster GPU is quicker. A quick check is described in step 7 |

## 3. Step-by-step: how to reproduce the results

### Step 1: Get the code

```bash
git clone <this-repository-url>
cd <repository-folder>
```

### Step 2: Create an environment and install the packages

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 3: Install the GPU version of PyTorch and check it

On Windows, `pip install ultralytics` often installs a PyTorch that cannot use the GPU. Install the CUDA build (check [pytorch.org](https://pytorch.org/get-started/locally/) for the command that matches your CUDA version):

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Then check that it works:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

You should see a version that ends in `+cu126` followed by `True`. If it prints `False`, training will run on the CPU and be very slow (see [Troubleshooting](#9-troubleshooting)).

### Step 4: Download the CarDD dataset

1. Download CarDD from the [official page](https://cardd-ustc.github.io/). Use the **COCO-format** version (`CarDD_COCO`). The other folders (such as the salient-object version) are not used.
2. Put it anywhere you like. The notebook needs a folder with this layout:

```
CarDD_COCO/
├── annotations/
│   ├── instances_train2017.json
│   ├── instances_val2017.json
│   └── instances_test2017.json
├── train2017/        2,816 images
├── val2017/          810 images
└── test2017/         374 images
```

Any other files in that folder (for example `image_info.xlsx` or a `labels` folder) are ignored.

### Step 5: Open the notebook and set the dataset path

1. Open `CarDamageDetectionFinalModel.ipynb` in VS Code (with the Python and Jupyter extensions) or in Jupyter. Select the Python environment you created in step 2 as the kernel.
2. Find the **configuration cell** (section 1.3, the one that starts with `# ---------------- Paths`) and change `CARDD_ROOT` to your dataset folder:

```python
CARDD_ROOT = Path(r"C:\path\to\CarDD_COCO")      # <-- change this line only
```

Everything else can stay as it is. The notebook creates two folders next to itself: `cardd_yolo/` (the converted dataset and augmented images) and `cardd_runs/` (the training runs).

### Step 6: Run the notebook

Click **Run All** (or run the cells from top to bottom). Do not skip cells, because later sections use variables from earlier ones. While it runs you should see these things:

| Stage | What you should see |
|---|---|
| Config cell | `GPU: <your GPU name>`. If it says `WARNING: no GPU found`, go back to step 3 |
| 2.1 Prepare data | `classes: ['dent', 'scratch', 'crack', 'glass shatter', 'lamp broken', 'tire flat']`, then the image counts for train, val and test. The first run copies the images and takes a few minutes. It is skipped on later runs |
| 2.2 and 2.3 | A grid of sample images with boxes, then a bar chart of boxes per class (imbalance about 11.4 : 1) |
| 3.2 Balancing | `Created 1500 augmented images`, a before/after bar chart and original-versus-augmented examples |
| 4.1 Training | The long stage. For each of the three runs you see one line per epoch, for example `[full_finetune] epoch 12/50 | train loss ... | val loss ... | val mAP50 ... | precision ... | recall ...`. Early stopping can end a run before epoch 50 |
| 5.x Comparison | A table of test scores for the three runs, a per-class table and charts, then `Final model for the rest of the notebook: full_finetune` |
| 6.x Final model | Accuracy tables, a confusion matrix (counts), PR and F1 curves, and failure examples |
| 7.x Severity | IoU and severity-accuracy tables, then a grid of final outputs: box, damage type and severity |

Training stages are **safe to re-run**: a run that finished is skipped (`already finished, skipping`), and a run that was interrupted resumes from its last epoch. To retrain a run from scratch, delete its folder inside `cardd_runs/`.

### Step 7 (optional): A quick check that the pipeline works

To see everything run in much less time, change these settings in the config cell before running (the numbers will be lower than the full results, but every stage runs):

```python
N_TRAIN, N_VAL, N_TEST = 500, 150, 100
FORCE_PREPARE = True
EPOCHS = 10
BALANCE_CLASSES = False
```

### Step 8 (optional): Reproduce the final outputs without retraining

If you only want the evaluation and severity results, use the provided model instead of training:

1. Run the install, imports, configuration and helper cells (sections 1.1 to 1.4) and the data preparation cell (section 2.1).
2. Copy `models/best.pt` to `cardd_runs/full_finetune/weights/best.pt` (create the folders).
3. Add and run a cell containing `FINAL_RUN = "full_finetune"`.
4. Run sections 6.1 to 7.2. Skip sections 3 to 5, which are the augmentation, training and run comparison.

The test scores, confusion matrix, failure examples, severity evaluation and final output images are then produced from the provided model.

### Where the outputs are saved

| Output | Location |
|---|---|
| Converted dataset (YOLO format) | `cardd_yolo/` |
| Augmented training images | `cardd_yolo/images/train_aug/` and `cardd_yolo/labels/train_aug/` |
| Trained models | `cardd_runs/<run name>/weights/best.pt` (and `last.pt`) |
| Training logs per epoch | `cardd_runs/<run name>/results.csv` |
| Augmented training batches | `cardd_runs/<run name>/train_batch*.jpg` |
| PR and F1 curves | `cardd_runs/eval_<run name>/` |
| Tables, confusion matrix and final output images | shown in the notebook (saved in its outputs) |

### Reproducibility notes

- All random seeds are fixed (`SEED = 42`), but GPU training is not fully deterministic, and early stopping can end a run at a slightly different epoch. Expect scores to differ from ours by up to about 0.02 mAP.
- The **ranking** should stay the same: full fine-tuning best, and the balanced run close to the frozen baseline.
- Each configuration was trained once.

## 4. What each part of the notebook does

| Section | Purpose |
|---|---|
| 1. Setup | Install, imports, one configuration cell with every setting, helper functions |
| 2. Data | Check the dataset path, convert COCO annotations to YOLO format, show sample images and the class imbalance |
| 3. Data augmentation | 3.1 on-the-fly augmentation settings. 3.2 builds the class-balancing images (training images only) |
| 4. Training | Trains three runs from COCO-pretrained YOLO11s, and shows augmented training batches |
| 5. Comparing the models | Test scores, per-class scores, effect of class balancing, learning curves, equal-epoch comparison, and automatic choice of the final model |
| 6. Final model evaluation | Precision, recall and detection accuracy, confusion matrix (counts), PR and F1 curves, failure examples |
| 7. Severity estimation | 7.1 scores the severity methods against the true damage masks. 7.2 produces the final output |

## 5. Settings you can change

All in the configuration cell (section 1.3).

| Setting | Default | Meaning |
|---|---|---|
| `CARDD_ROOT` | (your path) | Folder with `annotations/`, `train2017/`, `val2017/`, `test2017/` |
| `N_TRAIN`, `N_VAL`, `N_TEST` | 10000 | Maximum images per split. Large numbers use all of CarDD |
| `FORCE_PREPARE` | `False` | `True` rebuilds the converted dataset (needed after changing the numbers above) |
| `BALANCE_CLASSES` | `True` | `False` skips class balancing and the `frozen_balanced` run |
| `TARGET_PER_CLASS` | 1200 | Rare classes are raised to about this many boxes |
| `MAX_NEW_IMAGES` | 1500 | Cap on the number of augmented images |
| `MAX_COPIES_PER_IMAGE` | 5 | One image is never copied more than this many times |
| `MODEL` | `yolo11s.pt` | COCO-pretrained starting weights |
| `EPOCHS` | 50 | Maximum epochs per run |
| `PATIENCE` | 5 | Early stopping: stop after this many epochs without improvement |
| `IMGSZ` | 512 | Training image size in pixels |
| `BATCH` | 8 | Batch size. Lower to 4 if the GPU runs out of memory |
| `WORKERS` | 0 | Data-loading workers. 0 is safest on Windows |

## 6. Expected results

All scores are on the 374 test images, which were not used for training. The final model was picked among the three runs by test mAP50-95 (the validation set gives the same ranking).

![Test scores by run](results/scores_by_run.png)

| Run | Layers trained | Training data | Epochs run | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| `frozen_backbone` | later layers (first 10 frozen) | original | 50 | 0.711 | 0.656 | 0.685 | 0.517 |
| **`full_finetune`** (final model) | all layers | original | 50 | 0.759 | 0.656 | 0.718 | 0.551 |
| `frozen_balanced` | later layers (first 10 frozen) | original + 1,500 augmented | 44 | 0.719 | 0.639 | 0.682 | 0.520 |

mAP50-95 per damage type:

| Damage type | frozen_backbone | full_finetune | frozen_balanced |
|---|---|---|---|
| dent | 0.320 | 0.348 | 0.321 |
| scratch | 0.284 | 0.332 | 0.283 |
| crack | 0.141 | 0.174 | 0.103 |
| glass shatter | 0.850 | 0.901 | 0.864 |
| lamp broken | 0.675 | 0.702 | 0.649 |
| tire flat | 0.834 | 0.851 | 0.898 |

![mAP50-95 per damage type](results/per_class_map.png)

### Class imbalance and class balancing

The training set has 2,560 scratch boxes but only 225 tire flat boxes (11.4 : 1). The 1,500 extra images reduce this to 3.1 : 1.

![Class distribution before and after balancing](results/class_distribution.png)

### Learning curves

![Validation mAP50 and box loss per epoch](results/learning_curves.png)

### What the results show

- **Full fine-tuning scored best** (mAP50-95 0.551 against 0.517 with a frozen backbone), so it is the final model. The frozen runs learn faster in the first epochs, but full fine-tuning keeps improving and overtakes them.
- **Class balancing did not clearly help.** Overall mAP50-95 went from 0.517 to 0.520, but that run stopped at epoch 44 (early stopping) while the baseline used 50 epochs. It improved the rarest class (tire flat, +0.064) and glass shatter (+0.014) but lowered crack (-0.038) and lamp broken (-0.025). With one run each, small differences may be noise. A likely reason is that the copies come from the same original images, so they add little new variety.

  ![Change in mAP50-95 caused by class balancing](results/balancing_effect.png)

- **Cracks are the hardest type** (mAP50-95 of 0.10 to 0.17 in every run). They are thin and there are few of them. Dents and scratches also score only about 0.3, while glass, lamps and flat tires score well.
- Inference takes about 17 ms per image on the RTX 2050.

### Severity evaluation

CarDD includes the true mask of every damage, so the severity step can be scored. The **reference severity** comes from the true mask area, using the same per-type cut-offs. It is a stand-in for severity, not a person's judgement of repair cost. Five methods are compared on the 785 test damages:

| Method | Exact match | Within one level | Rated too severe |
|---|---|---|---|
| M1 box area, same thresholds for all types | 24.3% | 84.1% | 75.2% |
| M2 Otsu outline, same thresholds for all types | 48.5% | 92.6% | 46.0% |
| M3 adaptive outline, same thresholds for all types | 44.8% | 92.1% | 48.4% |
| M4 box area corrected per damage type, per-type thresholds | **85.0%** | 100.0% | 10.4% |
| M5 M4, but use the outline when believable (used in the final output) | 84.1% | 99.9% | 9.8% |

![Reference severity against the estimate from M4](results/severity_confusion_matrix.png)

- The simple box-area rule (M1) wrongly rates most damage as severe, because one set of cut-offs (1% and 5% of the image) is applied to every damage type, although typical damage size differs a lot between types (the median crack covers about 0.2% of the image, the median glass shatter about 52%). Judging each damage against others of its own type fixes most of this.
- The outline from Otsu or adaptive thresholding matches the true mask poorly (average IoU 0.233 and 0.236), and M5 is no better than M4. So the classical outline step adds little in practice, and the gain comes from the per-type calibration.

## 7. Try the model on your own photo

**Detection only (no dataset needed).** Download `models/best.pt`, then:

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
result = model.predict("your_car_photo.jpg", conf=0.25, imgsz=512)[0]
result.save("output.jpg")                 # image with boxes and damage types
for b in result.boxes:
    print(model.names[int(b.cls[0])], round(float(b.conf[0]), 2), [round(v) for v in b.xyxy[0].tolist()])
```

**Box, damage type and severity.** The severity step needs the per-type calibration, which the notebook builds from the CarDD training annotations in section 7.1. After running the notebook up to section 7.2 (or step 8 above), add a cell:

```python
out, findings = predict_v2("your_car_photo.jpg")   # returns the annotated image and a list of results
plt.figure(figsize=(10, 7)); plt.imshow(out); plt.axis("off"); plt.show()
print(findings)                                    # damage type, severity, confidence, area and box
```

## 8. How the method works

1. **Data.** CarDD has 4,000 images and six damage types, each annotated with a box and a pixel-level mask. All images are used: 2,816 train, 810 validation and 374 test images (6,211 / 1,744 / 785 damage boxes). The COCO annotations are converted to YOLO format, and images are resized to 512 px during training.
2. **Transfer learning.** Every model starts from YOLO11s weights pretrained on COCO. Three runs are compared:
   - `frozen_backbone`: the first 10 layers are frozen and only the later layers and detection head are trained.
   - `full_finetune`: all layers are trained.
   - `frozen_balanced`: like `frozen_backbone`, but with the class-balanced training set.

   Comparing the first two isolates the effect of transfer learning strategy. Comparing the first and third isolates the effect of class balancing, which is why only one run uses the balanced data. All runs use up to 50 epochs and early stopping with patience 5.
3. **On-the-fly augmentation (all runs).** Applied randomly each time an image is loaded: hue, saturation and brightness shifts, rotation up to 10 degrees, shift, zoom, left-right flip, mosaic and mixup. Nothing is saved to disk.
4. **Class-balancing augmentation (`frozen_balanced` only).** Extra augmented copies of training images that contain rare damage types, made with OpenCV:
   - the rarest class is raised first, up to about 1,200 boxes per class, with at most 1,500 new images and five copies per image;
   - each copy gets a random mix of flip, rotation up to 10 degrees, zoom between 0.8 and 1.2, shift up to 8%, brightness and contrast change, and blur or noise, with the boxes transformed too;
   - boxes are never deleted, and only training images are used, so validation and test data stay untouched.
5. **Severity.** CarDD has no severity labels, so severity is estimated from the size of the damage. For each detected box, the damage outline is found with the steps below. If the outline is believable for that damage type its area is used, otherwise the box area corrected by how much of its box that damage type usually fills. The size is then compared with other damage **of the same type** in the training set: below the median is minor, between the median and the 85th percentile is moderate, and above the 85th percentile is severe. Cracks, glass and broken lamps are at least moderate, and a flat tire is always severe.

![Steps for finding the damage outline](results/outline_flowchart.png)

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `WARNING: no GPU found`, or `torch.cuda.is_available()` prints `False` | Install the CUDA build of PyTorch (step 3) and restart the kernel. Update the NVIDIA driver if needed |
| Each epoch takes 30 minutes or more | Training is on the CPU. Fix the GPU setup first |
| `CUDA out of memory` | Set `BATCH = 4` in the configuration cell and run again |
| `Wrong CARDD_ROOT` assertion error | Point `CARDD_ROOT` at the folder that directly contains `annotations/` and the image folders |
| Training prints `already finished, skipping` and nothing trains | That run already exists in `cardd_runs/`. Delete its folder to retrain it |
| The notebook kernel crashes or restarts | Re-run the first cells (sections 1.2 to 1.4 and 2.1). Finished training runs are not lost, and an interrupted run resumes from its last epoch |
| `NameError` for a variable such as `FINAL_RUN` or `CONF` | A cell that defines it was not run after a restart. Run the earlier cells in order |
| Changed `N_TRAIN` or another data setting but nothing changed | Set `FORCE_PREPARE = True` so the converted dataset is rebuilt |

## 10. Limitations

- Severity is an **estimate from damage size**, not something the model learned, and it is relative to other damage of the same type. The reference used to score it comes from true mask area, not from a human appraiser.
- Thresholding is unreliable on glare, reflections and busy backgrounds.
- Each model was trained once, so differences of about 0.02 mAP should not be over-read.
- Only CarDD was used. Results on other cameras, angles or lighting are untested.
- A small model (YOLO11s), 512 px images and at most 50 epochs were used because of the 4 GB GPU.

## 11. Acknowledgements and disclaimer

- **CarDD dataset:** Wang, Li and Wu, *CarDD: A New Dataset for Vision-based Car Damage Detection* (IEEE Transactions on Intelligent Transportation Systems). See the [dataset page](https://cardd-ustc.github.io/) for its terms of use.
- **Ultralytics YOLO11** (AGPL-3.0) is used for training and inference.
- The starting idea came from [ReverendBayes/YOLO11m-Car-Damage-Detector](https://github.com/ReverendBayes/YOLO11m-Car-Damage-Detector). This project uses a different dataset and model size, a different training and evaluation design, and adds the severity step.

This project was created as an assignment for our Computer Vision course.
