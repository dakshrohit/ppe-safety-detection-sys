# PPE Safety Detection System

A Python computer-vision project for detecting workers and visible PPE compliance indicators in webcam or video frames. The implemented pipeline uses an Ultralytics YOLO model, converts its output to typed detection records, filters overlapping detections from opposing PPE classes, and displays annotated frames with timing information.

The current checkout covers model training, validation, dataset utilities, and a real-time detection demo. Tracking workers across frames, associating PPE with individual workers, violation rules, persistence, alert delivery, storage, and a dashboard are not implemented yet.

## Objectives and current features

- Detect five dataset classes: `helmet`, `no-helmet`, `no-vest`, `person`, and `vest`.
- Fine-tune a YOLO checkpoint with the provided training script and validate a trained model.
- Run inference on a webcam or video file with class-colored bounding boxes and an FPS/inference-time overlay.
- Resolve overlapping detections only for the configured mutually exclusive pairs (`helmet`/`no-helmet` and `vest`/`no-vest`).
- Inspect dataset label counts and optionally oversample images containing selected classes.
- Optionally display a third-party PPE model beside the project model for visual comparison. This is not a formal benchmark.

## Demo

The following demo and screenshots are hosted in the original project’s GitHub release and issue attachments. They are illustrative assets; model weights, source video, and reproducible evaluation outputs are not included in this checkout.

- [Watch the live detection demo](https://github.com/Abdelrahman-cs19/ppe-safety-detection/releases/download/v1.0.0/Screen.Recording.2026-09-12.204744.mp4)

![Detection demo screenshot](https://github.com/user-attachments/assets/5ff56239-c445-4f1b-80ab-70e6bac3cc80)

![Detection interface screenshot](https://github.com/user-attachments/assets/1d4d1a69-04f6-45ee-b1dc-e5da98dc20d4)

![Detection output screenshot](https://github.com/user-attachments/assets/a4d86823-5a83-42ba-8a02-7ae771a04bbf)

## Architecture

```mermaid
flowchart LR
    Data["YOLO-format dataset"] --> Train["scripts/train.py"]
    Train --> Weights["models/ppe_yolo.pt"]
    Data --> Evaluate["scripts/evaluate.py"]
    Weights --> Evaluate
    Evaluate --> Reports["Metrics, confusion matrix, PR curves"]

    Source["Webcam or video file"] --> Capture["OpenCV capture"]
    Capture --> Detector["PPEDetector / Ultralytics YOLO"]
    Weights --> Detector
    Detector --> Parsed["Detection records"]
    Parsed --> Filter["Pair-specific IoU conflict resolution"]
    Filter --> Overlay["OpenCV boxes and timing overlay"]
    Overlay --> Display["Display window"]

    Data -. "optional label analysis / oversampling" .-> Utilities["Dataset utility scripts"]
```

The `tracking/`, `association/`, `rules/`, `database/`, `alerts/`, and `dashboard/` packages currently contain only package initializers. Their presence does not indicate that those pipeline stages are available.

## Technology stack

- Python 3.11 (also the version used by the GitHub Actions workflow)
- Ultralytics YOLO 8.3.x, PyTorch 2.4.x, and TorchVision 0.19.x
- OpenCV 4.10.x and NumPy 1.26.x
- PyYAML, python-dotenv, and pytest
- Matplotlib and Seaborn for Ultralytics validation plots
- Optional model-comparison download via `huggingface_hub`

`requirements.txt` also pins Streamlit, SQLAlchemy, pandas, and python-telegram-bot, but dashboard, persistence, and Telegram alert features are not implemented in the current source.

## Repository structure

```text
.
├── config/config.py                  # Classes, runtime settings, and generated paths
├── detection/
│   ├── detector.py                   # Ultralytics inference wrapper
│   ├── postprocess.py                # Opposing-class IoU conflict resolution
│   └── schemas.py                    # Detection data structure
├── scripts/
│   ├── train.py                      # Model fine-tuning
│   ├── evaluate.py                   # Validation/test metrics and plots
│   ├── webcam_demo.py                # Webcam/video inference demo
│   ├── compare_models.py             # Optional visual side-by-side comparison
│   ├── download_reference_model.py   # Downloads comparison model
│   ├── dataset_stats.py              # Counts labels by class and split
│   └── oversample_minority_classes.py # Duplicates selected training image/label pairs
├── tests/                            # Lightweight model-free tests
├── utils/logger.py                   # Console and rotating-file logging
├── .github/workflows/tests.yml       # CI tests
├── requirements.txt
└── LICENSE
```

The `data/`, `models/`, `logs/`, and `runs/` paths are created or used at runtime and are not populated with training data or model weights in this checkout. `config/config.py` creates the data/model/log directories when imported.

## Installation and environment setup

Use Python 3.11 and run commands from the repository root.

```bash
git clone https://github.com/dakshrohit/ppe-safety-detection-system.git
cd ppe-safety-detection-system

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The pinned PyTorch packages may need to be replaced with the build appropriate for your operating system and CUDA version. Consult the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) if GPU support is required.

The project reads `PPE_DEVICE` and `PPE_LOG_LEVEL` from the process environment or a local `.env` file. No `.env.example` is present in this checkout. For example:

```bash
export PPE_DEVICE=cpu       # or cuda, cuda:0, or mps where supported
export PPE_LOG_LEVEL=INFO
```

### Dataset setup

The current repository does not include `data/data.yaml`, dataset files, or model weights. The previous project documentation identifies the data source as [Roboflow 100 Construction Safety (v1)](https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1), with a CC BY 4.0 dataset license. Obtain the dataset from its source, follow its attribution and license terms, and arrange the YOLO export as follows:

```text
data/
├── data.yaml
└── raw/
    ├── train/{images,labels}/
    ├── valid/{images,labels}/
    └── test/{images,labels}/
```

Create `data/data.yaml`, setting `path` to the absolute path of `data/raw` on your machine:

```yaml
path: /absolute/path/to/your/project/data/raw
train: train/images
val: valid/images
test: test/images

names:
  0: helmet
  1: no-helmet
  2: no-vest
  3: person
  4: vest
```

Keep the class order synchronized with `CLASS_NAMES` in `config/config.py`. The dataset and its labels are not included here; the source dataset documentation reports 1,206 images, but that count and split are not independently verifiable from this checkout.

## Usage

### Train

After setting up the dataset:

```bash
python -m scripts.train --model yolov8s.pt --epochs 100 --batch 16 --device 0
```

The defaults are 100 epochs, 640-pixel images, batch size 16, device `0`, patience 20, and run name `ppe_yolo_v1`. Set `--device cpu` for CPU training; choose a batch size suitable for available memory. Unless overridden, Ultralytics writes training artifacts under `runs/train/ppe_yolo_v1/`. The script copies the best checkpoint to `models/ppe_yolo.pt`.

### Evaluate

```bash
python -m scripts.evaluate --weights models/ppe_yolo.pt --split val
# Evaluate the held-out test split:
python -m scripts.evaluate --weights models/ppe_yolo.pt --split test
```

The evaluation script also accepts `--data`, `--imgsz`, and `--run-name`. By default, it writes validation outputs under `runs/val/ppe_yolo_eval/`.

### Run webcam or video inference

```bash
python -m scripts.webcam_demo
python -m scripts.webcam_demo --source 1
python -m scripts.webcam_demo --source path/to/video.mp4
python -m scripts.webcam_demo --weights path/to/other-model.pt --source 0
```

The default webcam source is camera index `0`; press `q` in the display window to exit. The default model path is `models/ppe_yolo.pt`. The overlay shows smoothed loop FPS and the model-reported inference time; these are distinct measurements.

### Dataset utilities and optional model comparison

```bash
python -m scripts.dataset_stats
python -m scripts.oversample_minority_classes --dry-run
python -m scripts.oversample_minority_classes --classes no-helmet no-vest --multiplier 3 --split train

python -m scripts.download_reference_model
python -m scripts.compare_models --source 0
```

Dataset utilities require `data/data.yaml` and the corresponding data tree. Oversampling writes duplicate image/label pairs when run without `--dry-run`; use it only on the training split. The comparison downloader fetches the community checkpoint [`harsh-77/ppe-detection`](https://huggingface.co/harsh-77/ppe-detection) from Hugging Face. Review and comply with the checkpoint publisher's terms. Side-by-side output is a visual sanity check only: the models may have different classes and are not evaluated on a common benchmark here.

### Tests

```bash
pytest tests/ -v
```

The included tests cover configuration consistency, detection geometry, and post-processing without requiring a trained model or GPU. CI runs these model-free tests on Python 3.11.

## Model configuration and evaluation

The training script defaults to the `yolov8s.pt` base checkpoint and fine-tunes it on the dataset YAML. Runtime inference loads `models/ppe_yolo.pt` by default, uses confidence threshold `0.45`, IoU threshold `0.5`, and image size `640`. `PPE_DEVICE` controls inference device selection and defaults to `cpu`; these settings are defined in `config/config.py`.

`scripts.evaluate` runs Ultralytics validation on `val` or `test` and logs mean precision, mean recall, mAP50, mAP50-95, and per-class AP50. With plots enabled, Ultralytics writes a confusion matrix and precision-recall plots in the validation run directory. To compare models meaningfully, use the same dataset split and image size and report the checkpoint and hardware. No dataset, trained weights, or current evaluation output is checked in, so this repository does not make a reproducible numerical performance claim.

## Limitations and future work

- The five-class model detects PPE/violation labels; it does not yet detect gloves or safety glasses.
- Dataset and weights must be obtained or generated separately. Results depend on data quality, lighting, camera placement, and domain match.
- There is no worker tracking, PPE-to-worker association, multi-frame violation confirmation, database, alert system, or dashboard implementation.
- The reference-model comparison is visual, not a statistically controlled benchmark.

Potential next steps include adding and testing the planned pipeline packages, broadening and documenting the training data, and publishing reproducible per-class metrics and hardware-specific inference measurements.

## Contributions and license

Contributions are welcome through issues and pull requests. Please include the behavior changed and relevant test results; do not commit private datasets, model weights, credentials, or generated run artifacts.

This project is distributed under the MIT License; see [LICENSE](LICENSE). The existing license notice identifies the original copyright holder and is retained. The dataset has separate CC BY 4.0 terms and attribution requirements; follow the dataset provider’s current terms when using or redistributing it.
