# Car Damage Detection with YOLO11 (CarDD)

Detects damage on car photos and reports, for each damage, a **bounding box**, the **damage type** (dent, scratch, crack, glass shatter, lamp broken, tire flat) and an **estimated severity** (minor / moderate / severe).

The project compares transfer learning strategies (frozen backbone vs full fine-tuning), tests class-balancing augmentation for the rare damage types, and adds a severity step built from classical OpenCV techniques. It is a Computer Vision course project, based on the idea of [ReverendBayes/YOLO11m-Car-Damage-Detector](https://github.com/ReverendBayes/YOLO11m-Car-Damage-Detector) but trained on a different dataset (CarDD) with a different pipeline.

![Example output](results/example_output.png)

## How it works

1. **Data.** The CarDD COCO annotations are converted to YOLO format. All of CarDD is used: 2,816 train, 810 val and 374 test images (6,211 / 1,744 / 785 damage boxes).
2. **Transfer learning.** Every model starts from YOLO11s weights pretrained on COCO. Three runs are compared (see below). Training uses 512 px images, batch size 8, up to 50 epochs and early stopping with patience 5.
3. **Augmentation.**
   - *On the fly (all runs):* colour shifts, rotation up to 10 degrees, shift, zoom, left-right flip, mosaic and mixup, applied automatically during training.
   - *Class balancing (one run only):* 1,500 extra augmented copies of images that contain rare damage types, made with OpenCV (flip, small rotation and zoom, brightness and contrast, blur or noise, with the boxes transformed too). Only training images are touched. This lowers the class imbalance from 11.4 : 1 to 3.1 : 1.
4. **Severity.** CarDD has no severity labels, so severity is estimated from the size of the damage. Inside each detected box the damage outline is found with Gaussian blur, a threshold (Otsu or adaptive), morphological opening and closing, and the largest contour. If the outline is believable for that damage type its area is used, otherwise the box area corrected by how much of its box that damage type usually fills. The size is then compared with other damage **of the same type** in the training set (below the 50th percentile is minor, above the 85th is severe). Cracks, glass and broken lamps are at least moderate, and a flat tire is always severe.

## Results

All scores are on the 374 test images, never used for training or tuning.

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

**What the results show**

- **Full fine-tuning scored best** (mAP50-95 0.551 against 0.517 with a frozen backbone), so it is the final model.
- **Class balancing did not clearly help.** Overall mAP50-95 went from 0.517 to 0.520, but that run stopped at epoch 44 (early stopping) while the baseline used 50 epochs. It improved the rarest class (tire flat, +0.064) and glass shatter (+0.014) but lowered crack (-0.038) and lamp broken (-0.025). With one run each, small differences may be noise. A likely reason is that the copies come from the same few original images, so they add little new variety.
- **Cracks are the hardest type** (mAP50-95 of 0.10 to 0.17 in every run). They are thin and there are few of them. Dents and scratches also score only about 0.3, while glass, lamps and flat tires score well.
- The notebook also has a confusion matrix, PR and F1 curves, failure examples, and an accuracy breakdown (correct, wrong and missed detections) for the final model.

### Severity evaluation

CarDD includes the true mask of every damage, so the severity step can be scored. The reference severity comes from the true mask area, using the same per-type cut-offs. It is a stand-in for severity, not a person's judgement of repair cost.

| Method | Exact match | Within one level | Rated too severe |
|---|---|---|---|
| M1 box area, same thresholds for all types | 24.3% | 84.1% | 75.2% |
| M2 Otsu outline, same thresholds for all types | 48.5% | 92.6% | 46.0% |
| M3 adaptive outline, same thresholds for all types | 44.8% | 92.1% | 48.4% |
| M4 box area corrected per damage type, per-type thresholds | **85.0%** | 100.0% | 10.4% |
| M5 M4, but use the outline when believable (used in the final output) | 84.1% | 99.9% | 9.8% |

The simple box area wrongly rates most damage as severe, because a thin scratch has a large box. Judging each damage against others of its own type fixes most of this.

The outline from Otsu or adaptive thresholding matches the true mask poorly (average IoU 0.233 and 0.236), and M5 is no better than M4. So the classical outline step adds little in practice, and the gain comes from the per-type calibration.

## Limitations

- Severity is an **estimate from damage size**, not something the model learned, and it is relative to other damage of the same type.
- Thresholding is unreliable on glare, reflections and busy backgrounds.
- Each model was trained once, so differences of about 0.02 mAP should not be over-read.
- Only CarDD was used. Results on other cameras, angles or lighting are untested.

## Try it

**Quick test (detection only).** Download `best.pt` from `models/`, then:

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
result = model.predict("your_car_photo.jpg", conf=0.25, imgsz=512)[0]
result.save("output.jpg")                 # image with boxes and damage types
for b in result.boxes:
    print(model.names[int(b.cls[0])], round(float(b.conf[0]), 2), [round(v) for v in b.xyxy[0].tolist()])
```

This gives boxes and damage types. The severity step lives in the notebook (section 7).

**Reproduce everything.**

1. `pip install -r requirements.txt`. For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).
2. Download CarDD from the [official page](https://cardd-ustc.github.io/) and place the COCO version so that `annotations/`, `train2017/`, `val2017/` and `test2017/` sit in one folder.
3. Open `CarDamageDetectionFinalModel.ipynb`, set `CARDD_ROOT` in section 1.3 to that folder, and run all cells.

Training all three models takes several hours on a laptop GPU. It was developed on an NVIDIA RTX 2050 (4 GB) with Python 3.12 and PyTorch 2.14 (CUDA 12.6).

## Repository contents

```
CarDamageDetectionFinalModel.ipynb   full pipeline with saved outputs
models/best.pt                       final model (full fine-tune)
results/                             plots used in this README
requirements.txt
```

The dataset and the training runs are not included.

## Credits

- **CarDD dataset:** Wang, Li and Wu, *CarDD: A New Dataset for Vision-based Car Damage Detection* (IEEE Transactions on Intelligent Transportation Systems). See the [dataset page](https://cardd-ustc.github.io/) for its terms of use.
- **Ultralytics YOLO11** (AGPL-3.0), used for training and inference.
- Idea and starting point: [ReverendBayes/YOLO11m-Car-Damage-Detector](https://github.com/ReverendBayes/YOLO11m-Car-Damage-Detector).
