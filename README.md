# 🤖 OpenCV + YOLOv11 — Computer Vision Projects

A collection of computer vision mini-projects built with **OpenCV** and **YOLOv11** (Ultralytics).  
Each sub-project walks through classic image processing techniques and finishes with modern deep-learning-based detection.

---

## 📂 Projects

### 🧍 [`human detection project/`](./human%20detection%20project/)
Detects humans in a static image using skin-tone HSV masking and YOLOv11.

| Step | Technique |
|------|-----------|
| 1 | Grayscale Conversion |
| 2 | Gaussian Blur |
| 3 | Binary Thresholding |
| 4 | Morphological Opening |
| 5 | HSV Skin-Tone Masking |
| 6 | YOLOv11 Detection & Annotation |

---

### 🐱 [`animal_detction/`](./animal_detction/)
Detects animals in a static image using neutral-tone HSV masking and YOLOv11.

| Step | Technique |
|------|-----------|
| 1 | Resize |
| 2 | Crop (Region of Interest) |
| 3 | Grayscale Conversion |
| 4 | Gaussian Blur |
| 5 | Binary Thresholding |
| 6 | Morphological Opening |
| 7 | HSV Colour Analysis & Masking |
| 8 | YOLOv11 Detection & Annotation |

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/OpenCV.git
cd OpenCV
```

### 2. Create a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install opencv-python numpy ultralytics
```

> **Note:** YOLO model weights (`*.pt`) are **not** included in this repo.  
> They are downloaded automatically by Ultralytics on first run.

---

## ▶️ Run a Project

```bash
# Human detection
cd "human detection project"
python human_detection.py

# Animal detection
cd animal_detction
python ani_detection.py
```

---

## 🛠 Requirements

- Python **3.9+**
- `opencv-python`
- `numpy`
- `ultralytics` (YOLOv11)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
