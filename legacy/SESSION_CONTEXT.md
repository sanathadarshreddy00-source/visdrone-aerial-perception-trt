# Session Context - VisDrone Object Detection Project

## Project Goal
Train an object detection model on VisDrone dataset to beat MATLAB baseline of **7.23% mAP@0.5**

---

## Current Status: FRESH START (After YOLOv4 Failure)

### What Happened (Previous Session Summary)

**Approach:** Custom YOLOv4 implementation using PyTorch_YOLOv4 repository as reference

**12 Training Runs - All Failed:**
- **Runs 1-6:** Complete failures (0% mAP, wrong lambda weights, various bugs)
- **Run 7-9:** Fixed lambda weights but wrong learning rates → divergence
- **Run 10:** "Good" training loss (0.43) but **0% mAP** at evaluation (conf_thresh=0.25)
- **Run 11:** Switched to COCO anchors - stopped early
- **Run 12:** Never started

**Root Cause Analysis:**
1. **Lambda weights were 10× wrong** (box=0.5 should be 0.05)
2. **Objectness target confusion:** IoU-based vs 1.0-based targets
3. **Low confidence predictions:** Model predicted 0.1-0.5 confidence (below 0.25 threshold)
4. **Mismatch with reference:** PyTorch_YOLOv4 repo is for COCO, not VisDrone
5. **Anchor confusion:** Custom vs COCO anchors testing
6. **Multiple hyperparameter issues:** LR too high, batch size too small, scheduler too aggressive

**Critical Issue:** Even when training loss looked good (obj=0.06), inference produced predictions with confidence <0.25, resulting in 0% mAP. Could not determine if this was:
- Training issue (model not learning high confidence)
- Inference issue (bug in prediction extraction)
- Evaluation issue (threshold mismatch)

**Decision:** Abandon YOLOv4 custom implementation → Switch to YOLOv8 (proven, maintained, built-in VisDrone support)

---

## Current Directory Structure

```
Second Project/
├── Annotations/
│   └── _train/              # 1,610 annotation .txt files (VisDrone format)
├── images1/
│   └── images/              # 1,610 training .jpg images
├── VisDrone2019-VID-val/    # Validation video data (sequences + annotations)
├── BASELINE_INFO.md         # MATLAB baseline details
└── SESSION_CONTEXT.md       # This file
```

**All YOLOv4 code, checkpoints, and logs have been deleted for clean slate.**

---

## Dataset Information

### VisDrone 2019 Detection Challenge

**Classes (10):**
```
1. pedestrian       (most common: ~31% of objects)
2. people
3. bicycle
4. car              (second most: ~29%)
5. van
6. truck
7. tricycle
8. awning-tricycle
9. bus
10. motor
```

**Dataset Statistics:**
- Training: 1,610 images
- Test: Separate set (not in current directory)
- Input resolution: Varies (typically 1080p drone footage)
- Object characteristics:
  - **68% small objects** (<32 pixels)
  - Median box size: **20×23 pixels**
  - Aerial perspective (top-down/oblique)
  - High density, occlusion challenges

**Annotation Format (VisDrone):**
```
<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
```
Each .txt file corresponds to same-named .jpg image.

**Split Used:**
- Original dataset had train/val/test splits
- Previous work used `Annotations/_train` (1610 images) with 80/20 split:
  - Training: 1288 images
  - Validation: 322 images

---

## MATLAB Baseline

**Performance:** 7.23% mAP@0.5

**Method:** YOLOv4 with COCO pretrained weights (exact hyperparameters unknown)

**Goal:** Beat this baseline with PyTorch implementation

**Note:** 7.23% might seem low, but VisDrone is extremely challenging due to:
- Tiny objects (20×23 px median)
- Dense scenes
- Aerial perspective distortion
- Class imbalance

---

## Recommended Next Steps: YOLOv8

### Why YOLOv8?

**Advantages over custom YOLOv4:**
1. ✅ **Built-in VisDrone support** - Official dataset type
2. ✅ **Maintained codebase** - Ultralytics (2023+), active development
3. ✅ **Proven results** - Benchmarks exist for VisDrone
4. ✅ **Simple API** - No custom loss/training code needed
5. ✅ **Better defaults** - Hyperparameters tuned for modern datasets
6. ✅ **Easy debugging** - Clear logs, better error messages

**Training would be:**
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # Nano model (fastest, good starting point)
results = model.train(
    data='visdrone.yaml',
    epochs=60,
    imgsz=640,
    batch=8,
    device=0
)
```

### YOLOv8 Model Options

| Model | Size | Speed | mAP (COCO) | Params | Best For |
|-------|------|-------|------------|--------|----------|
| yolov8n | 6MB | Fastest | 37.3% | 3.2M | Quick experiments |
| yolov8s | 22MB | Fast | 44.9% | 11.2M | Speed/accuracy balance |
| yolov8m | 52MB | Medium | 50.2% | 25.9M | Production |
| yolov8l | 87MB | Slow | 52.9% | 43.7M | High accuracy |

**Recommendation:** Start with **yolov8n** (nano) for quick validation, then scale up if needed.

---

## Key Learnings from YOLOv4 Failures

### Issues to Avoid:

1. **Don't use outdated/unmaintained repos** - PyTorch_YOLOv4 was for different use case
2. **Verify hyperparameters early** - Lambda weights were 10× wrong for 6 runs
3. **Test inference DURING training** - Don't wait until end to discover 0% mAP
4. **Monitor actual prediction values** - Loss can be low while predictions are useless
5. **Use proven implementations** - Custom code = exponential debugging time
6. **Check confidence thresholds** - Eval at 0.25 but model predicted <0.25
7. **Validate data pipeline first** - Ensure augmentations don't break boxes

### What Actually Worked:

- Dataset loading (VisDroneDataset class was correct)
- Basic augmentation (pad, flip, brightness/contrast)
- Batch size 8 fit in 6GB GPU
- Learning rate ~0.0001 was stable (for YOLOv4)

---

## Environment Setup (Already Configured)

**Conda Environment:** `cv310`
```bash
conda activate cv310
```

**Key Packages:**
- PyTorch (with CUDA support)
- torchvision
- numpy, opencv-python
- matplotlib
- albumentations (for augmentation)

**GPU:** RTX 3060 (6GB VRAM)
- Can handle batch_size=8 at 320×320
- May need batch_size=4 at 640×640 for YOLOv8

---

## Next Session TODO

### Immediate Actions:

1. **Install Ultralytics YOLOv8:**
   ```bash
   pip install ultralytics
   ```

2. **Create VisDrone YAML config** for YOLOv8:
   - Define paths to images/annotations
   - List 10 classes
   - Specify train/val split

3. **Convert annotations if needed:**
   - Check if VisDrone format → YOLO format conversion required
   - YOLOv8 expects: `<class> <x_center> <y_center> <width> <height>` (normalized)

4. **Start baseline training:**
   - Model: yolov8n.pt
   - Epochs: 20 (quick test)
   - Monitor: mAP, loss curves
   - Validate predictions visually

5. **If working (mAP > 0%):**
   - Scale up: yolov8s or yolov8m
   - Tune: epochs=60-100, imgsz=640
   - Goal: Beat 7.23% mAP

### Long-term Plan:

- **Phase 1:** Get YOLOv8n working (mAP > 0%)
- **Phase 2:** Optimize (larger model, tuning)
- **Phase 3:** Beat 7.23% baseline
- **Phase 4:** Document final approach

---

## Important Notes

- **Validation data:** Use same 80/20 split as YOLOv4 (1288 train / 322 val) for fair comparison
- **Evaluation metric:** mAP@0.5 (to match MATLAB baseline)
- **Input size:** Start with 640×640 (YOLOv8 default), can reduce to 320 if memory issues
- **Patience:** VisDrone is hard - even small improvements over 7.23% are significant

---

## Questions for Next Session

1. Should we convert VisDrone annotations to YOLO format manually, or use YOLOv8's built-in parser?
2. What confidence threshold should be used for evaluation? (0.25 failed in YOLOv4)
3. Should we use pretrained COCO weights or train from scratch?
4. Do we need to compute custom anchors for YOLOv8, or use defaults?

---

**Status:** Ready to start fresh with YOLOv8 approach. Dataset intact, environment ready.
