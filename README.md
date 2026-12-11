# 🛣️ Road Damage AI — Sri Lanka 🇱🇰

### AI-Powered Road Damage Detection & Road Condition Assessment System

> 🚧 **34 road defects. Colombo, Sri Lanka. One AI system. A real-world test.** 🤖

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv)
![JavaScript](https://img.shields.io/badge/JavaScript-Canvas%20%7C%20getUserMedia-F7DF1E?logo=javascript&logoColor=black)
![Status](https://img.shields.io/badge/Status-Prototype-orange)

What if a road could be inspected using AI instead of relying only on manual inspection?

**Road Damage AI** is a web-based system that detects pavement distress from **images, videos, and a live camera / dashcam feed** using a custom-trained **YOLO (Ultralytics)** model. It counts **unique** defects (not repeated detections of the same pothole across frames) and turns them into a simple **AI-based Road Condition Score (0–100)**.

---

## 📑 Table of Contents

- [Features](#-features)
- [Detected Damage Classes](#-detected-damage-classes)
- [Real-World Colombo Test](#️-real-world-colombo-test)
- [How It Works](#️-how-it-works)
- [Road Condition Score](#-ai-based-road-condition-score)
- [Tech Stack](#️-tech-stack)
- [Project Structure](#-project-structure)
- [Installation & Running](#-installation--running)
- [Training Your Own Model](#-training-your-own-model)
- [API Endpoints](#-api-endpoints)
- [Limitations](#️-limitations)
- [Roadmap](#️-roadmap)
- [Author](#-author)

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 📷 | **Image analysis** | Upload a road photo and get an annotated result with bounding boxes |
| 🎥 | **Video analysis** | Videos are analyzed frame-by-frame with a real-time box overlay |
| 📹 | **Live camera / dashcam** | Browser camera access via `getUserMedia`, frames sent to the model every 500 ms |
| 🧠 | **Custom YOLO model** | Fine-tuned from `yolo11n.pt` on road damage data |
| 🎯 | **Confidence scores** | Each detection shows its class and confidence |
| 🎚️ | **Adjustable sensitivity** | Slider (10–90%) mapped to the YOLO confidence threshold |
| 🔗 | **IoU-based tracking** | The same defect seen in many frames is counted only once |
| 🧮 | **Automatic counting** | Live counters per defect type + total |
| 📊 | **Road Condition Score** | Weighted distress points → score 0–100 |
| 🚦 | **Condition labels** | Excellent → Good → Fair → Poor → Very Poor |
| 🖥️ | **Monitoring dashboard** | Dark-themed dashboard with live badge, FPS counter, toasts, fullscreen mode |
| 📱 | **Responsive UI** | Works on desktop and mobile screens, with Sinhala + English labels |

---

## 🚧 Detected Damage Classes

| Code | Damage Type | Description | Score Weight |
|---|---|---|---|
| **D00** | Longitudinal Crack | Crack running along the direction of the road | 1 |
| **D10** | Transverse Crack | Crack running across the road | 1 |
| **D20** | Alligator Crack | Interconnected cracks forming a "crocodile skin" pattern | 2 |
| **D40** | Pothole | Bowl-shaped hole in the road surface | 3 |

> The dataset also contains D43 / D44 / D50 labels, which are merged into an **Other Corruption** class during conversion. These are detected by the model but not used in the condition score.

---

## 🛣️ Real-World Colombo Test

The system was tested on a real road route in Colombo:

```
Colombo 07 → Town Hall → Viharamahadevi Park → C.W.W. Kannangara Mawatha
→ Dharmapala Mawatha → Lipton Circle → Hyde Park Corner → Union Place
→ Nawam Mawatha → Sir James Peiris Mawatha → Colombo City Centre
→ Beira Lake → Gangaramaya → Colombo 02
```

### 📊 Result: **34 pavement defects detected**

> ⚠️ This is an **initial prototype field test**, not an official engineering road survey or a statistical validation of model accuracy.

### 🎬 Real-World Test Demo Video

<p align="center">
  <a href="https://www.linkedin.com/feed/update/urn:li:activity:7509529295942369280/">
    <img src="docs/demo-thumbnail.png" alt="Road Damage AI – Colombo real-world test demo (click to watch on LinkedIn)" width="800">
  </a>
  <br>
  <a href="https://www.linkedin.com/feed/update/urn:li:activity:7509529295942369280/">
    <img src="https://img.shields.io/badge/▶%20Watch%20Demo-LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="Watch demo on LinkedIn">
  </a>
</p>

<!-- OPTIONAL: play the video directly inside GitHub.
     Edit this README on GitHub, drag & drop your demo .mp4 (max 100 MB) here,
     and GitHub will paste a link like the one below. It plays inline. -->
<!-- https://github.com/user-attachments/assets/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx -->

---

## ⚙️ How It Works

```
 ┌──────────────┐    frame (JPEG)    ┌──────────────┐    boxes + labels    ┌──────────────────┐
 │  Browser     │ ─────────────────▶ │  Flask API   │ ───────────────────▶ │  Browser         │
 │  Camera /    │                    │  YOLO model  │                      │  Canvas overlay  │
 │  Video /     │                    │  (best.pt)   │                      │  IoU tracker     │
 │  Image       │                    └──────────────┘                      │  Counter + Score │
 └──────────────┘                                                          └──────────────────┘
```

1. **Capture** – The browser grabs a still frame from the video or camera using a hidden canvas.
2. **Detect** – The frame is sent to `/predict_frame`. Flask runs YOLO and returns only box coordinates, labels and confidence (no re-encoded image, so it stays fast).
3. **Draw** – Boxes are drawn on an HTML5 canvas over the video in real time.
4. **Track** – A lightweight IoU tracker matches new boxes with existing ones of the same class.
5. **Count & Score** – Only new, unmatched defects are counted. The counts feed the Road Condition Score.

### 🔗 Solving the duplicate detection problem

The same pothole can appear in dozens of video frames. Simply adding up per-frame detections would turn **one** pothole into **"50 potholes"**.

To fix this, the system uses an **IoU (Intersection over Union) tracker**:

- A new detection is compared with active tracks of the **same class**.
- If **IoU ≥ 0.3**, it is the same physical defect → its position is updated, but it is **not counted again**.
- If no match is found, it is a **new defect** → the counter increases and a toast alert is shown.
- Tracks not seen for **40 ticks (~20 seconds)** are removed, so a genuinely new defect in the same area can be counted later.

> This is a project-level tracker, not a full production tracker such as SORT or DeepSORT.

---

## 📊 AI-Based Road Condition Score

**Step 1 – Distress Points**

```
Distress Points = (Longitudinal × 1) + (Transverse × 1) + (Alligator × 2) + (Pothole × 3)
```

**Step 2 – Score (0–100)**

```
Road Condition Score = 100 × e^(−Distress Points / 30)
```

**Step 3 – Classification**

| Score | Condition |
|---|---|
| 85 – 100 | 🟢 Excellent |
| 70 – 84.9 | 🟢 Good |
| 55 – 69.9 | 🟡 Fair |
| 40 – 54.9 | 🟠 Poor |
| 0 – 39.9 | 🔴 Very Poor |

> ⚠️ This is a **simplified, project-specific indicator**. It is **not** an official ASTM D6433 Pavement Condition Index (PCI) calculation.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Model | YOLO11 (Ultralytics), PyTorch |
| Backend | Python, Flask |
| Image / Video processing | OpenCV, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Live drawing | HTML5 Canvas |
| Camera access | `getUserMedia` API |
| Dataset tools | Pillow, tqdm, XML (Pascal VOC → YOLO) |

---

## 📁 Project Structure

```
road-damage-ai/
├── app.py                    # Flask server + YOLO inference routes
├── best.pt                   # Custom-trained YOLO weights
├── yolo11n.pt                # Base YOLO11 nano weights (for training)
├── train.py                  # Training script
├── convert_xml_to_yolo.py    # Pascal VOC XML → YOLO label converter
├── data.yaml                 # Dataset config (paths + class names)
├── requirements.txt
├── templates/
│   └── index.html            # Dashboard UI
└── static/
    ├── style.css             # Dashboard styling
    ├── script.js             # Camera, overlay, IoU tracker, score logic
    ├── uploads/              # Uploaded files (auto-created)
    └── results/              # Annotated outputs (auto-created)
```

> Flask expects `index.html` inside `templates/` and `style.css` / `script.js` inside `static/`.

---

## 🚀 Installation & Running

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/road-damage-ai.git
cd road-damage-ai
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

### 5. Open in your browser

```
http://127.0.0.1:5000
```

> 📹 **Camera note:** Browsers only allow camera access on `localhost` or over **HTTPS**. To use a phone as a dashcam on your local network, run the app behind HTTPS (for example with a tunnel such as ngrok).

---

## 🧠 Training Your Own Model

### 1. Prepare the dataset

Place the raw data (Pascal VOC XML annotations) like this:

```
Data/
├── train/
│   ├── images/
│   └── annotations/     # XML files (subfolders allowed)
└── test/
    └── images/
```

### 2. Convert XML → YOLO format

```bash
python convert_xml_to_yolo.py
```

This creates a `dataset/` folder with `images/` and `labels/` in YOLO format.

### 3. Train

```bash
python train.py
```

Default training settings (CPU-friendly):

| Setting | Value |
|---|---|
| Base model | `yolo11n.pt` |
| Epochs | 100 |
| Image size | 640 |
| Batch size | 4 |
| Optimizer | SGD |
| Device | CPU |

> 💡 If you have an NVIDIA GPU, change `device = "cpu"` to `device = 0` in `train.py` and increase the batch size for much faster training.

### 4. Use the new weights

After training, copy the weights into the project root:

```
runs/detect/train/weights/best.pt  →  ./best.pt
```

---

## 🔌 API Endpoints

| Method | Endpoint | Input | Output |
|---|---|---|---|
| `GET` | `/` | — | Dashboard page |
| `POST` | `/predict_image` | `file`, `confidence` | Annotated image URL + class counts |
| `POST` | `/predict_frame` | `frame`, `confidence` | Box coordinates, labels, confidence, frame size |
| `POST` | `/predict_video` | `file`, `confidence` | Annotated video URL + per-frame counts |

**Example `/predict_frame` response:**

```json
{
  "boxes": [
    { "x1": 120.5, "y1": 340.2, "x2": 260.8, "y2": 410.0,
      "label": "Pothole", "code": "D40", "conf": 0.78 }
  ],
  "counts": { "D00": 0, "D10": 0, "D20": 0, "D40": 1, "OTHER": 0 },
  "width": 1280,
  "height": 720
}
```

**Inference image sizes:** images use `imgsz=960` (to catch finer cracks), live frames use `imgsz=800`.

---

## ⚠️ Limitations

- Prototype system — accuracy has **not** been formally validated on a labelled test set.
- The IoU tracker is simple; fast camera movement or overlapping defects can cause missed matches or double counts.
- Lighting, shadows, wet roads, road markings and manhole covers can cause false positives.
- The Road Condition Score is project-defined, not an official PCI.
- No defect size or severity measurement yet (a small crack and a wide crack count the same).

---

## 🗺️ Roadmap

- [ ] 📍 GPS-based defect mapping
- [ ] 🗺️ Road condition heatmaps
- [ ] 📏 Defect size and severity estimation
- [ ] 🧾 Exportable inspection reports (PDF / CSV)
- [ ] 🔁 Stronger tracking (ByteTrack / DeepSORT)
- [ ] 🛣️ Larger-scale testing across more Sri Lankan roads
- [ ] 🏙️ Smart infrastructure / maintenance dashboard integration

---

## 💬 Feedback

What would you add to make this system more useful for real-world road maintenance?
Open an **issue** or start a **discussion** — ideas are welcome!

---

## 👤 Author

**Pathum Jayasundara**
Computer Science & Technology Undergraduate — Sabaragamuwa University of Sri Lanka

<!-- Add your links -->
<!-- [LinkedIn](https://linkedin.com/in/your-profile) • [GitHub](https://github.com/your-username) -->

---

## 🙏 Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- Road damage dataset with D00 / D10 / D20 / D40 annotation codes (RDD-style labelling)
- [OpenCV](https://opencv.org/) and [Flask](https://flask.palletsprojects.com/)

---

<p align="center">
  Made with ❤️ in Sri Lanka 🇱🇰 &nbsp;•&nbsp; From detecting road damage to turning road data into actionable information 🤖🛣️
</p>

`#ArtificialIntelligence` `#ComputerVision` `#YOLO` `#PotholeDetection` `#SmartInfrastructure` `#SriLanka`
