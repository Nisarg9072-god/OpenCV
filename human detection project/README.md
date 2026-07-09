# 🧍 Human Detection with OpenCV & YOLOv11

A Python project that demonstrates classic **image processing techniques** using OpenCV, combined with modern **object detection** powered by YOLOv11 (via Ultralytics).

---

## 📌 Features

| Step | Technique | Purpose |
|------|-----------|---------|
| 1 | **Grayscale Conversion** | Reduces image to single-channel intensity |
| 2 | **Gaussian Blur** | Smooths edges and reduces noise |
| 3 | **Binary Thresholding** | Converts image to pure black & white |
| 4 | **Morphological Opening** | Removes small noise blobs |
| 5 | **HSV Skin-Tone Masking** | Highlights skin-coloured regions |
| 6 | **YOLOv11 Detection** | Detects and labels humans & objects |

---

## 🗂 Project Structure

```
human detection project/
├── human_detection.py   # Main script
├── sample.jpg           # Test image (add your own)
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

> **Note:** Model weights (`yolo11n.pt`) are excluded from the repository.  
> They will be **downloaded automatically** by Ultralytics on first run.

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd "human detection project"
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your image
Place a `sample.jpg` in the project folder, or update `IMAGE_PATH` in `human_detection.py`.

### 5. Run
```bash
python human_detection.py
```

---

## 🛠 Requirements

- Python 3.9+
- OpenCV (`opencv-python`)
- NumPy
- Ultralytics (YOLOv11)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
