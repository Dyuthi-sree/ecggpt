# 🫀 ECG-GPT — Arrhythmia Classifier + LLM Clinical Report Generator

## What it does
1. **Loads real ECG signals** from MIT-BIH Arrhythmia Database (via PhysioNet) or your own CSV
2. **Filters and processes** the signal (0.5–45Hz bandpass, R-peak detection, HRV features)
3. **Classifies arrhythmia** using a 1D-ResNet into 10 classes
4. **Generates a structured clinical report** using Claude AI (LLM)
5. **Exports** the report as a downloadable .txt file

## Arrhythmia Classes
- Normal Sinus Rhythm
- Atrial Fibrillation
- First-degree AV Block
- Left Bundle Branch Block
- Right Bundle Branch Block
- ST Depression / ST Elevation
- Premature Ventricular Contraction
- Supraventricular Tachycardia
- Bradycardia

## Setup & Run

### Step 1 — Navigate to project folder
```bash
cd ecggpt
```

### Step 2 — Create and activate virtual environment
```bash
python -m venv .venv
source .venv/bin/activate       # Mac/Linux
.venv\Scripts\activate          # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

Opens at: http://localhost:8501

---

## Using the App

### Option A — MIT-BIH Sample (Recommended to start)
- Select any record number (100–115) from the dropdown
- Click **Load Record** — downloads directly from PhysioNet (requires internet)
- Click **Generate Clinical Report**

### Option B — Upload your own ECG
- Upload a `.csv` file with one column of mV values
- Sampling rate assumed: 360 Hz

### Option C — Synthetic Demo
- Set heart rate and duration with sliders
- Toggle AFib simulation checkbox
- Click **Generate Signal**

---

## Tech Stack
| Component | Technology |
|---|---|
| Signal Processing | SciPy (bandpass filter, peak detection) |
| HRV Analysis | Custom NumPy pipeline |
| Deep Learning Model | 1D ResNet (PyTorch) |
| ECG Data | wfdb (MIT-BIH via PhysioNet) |
| Report Generation | Claude API (Anthropic) |
| Frontend | Streamlit + Plotly |

## Dataset
**MIT-BIH Arrhythmia Database** — 48 half-hour ECG recordings from 47 subjects, sampled at 360 Hz. Gold standard benchmark for arrhythmia research since 1980. Free via PhysioNet.

## Note on the Model
The 1D-ResNet is initialized with random weights for this demo. To train it properly:
1. Download full MIT-BIH annotations via `wfdb`
2. Segment beats around R-peaks (±100 samples)
3. Train with CrossEntropyLoss for ~20 epochs
4. Save weights with `torch.save(model.state_dict(), 'ecgresnet.pth')`
5. Load with `model.load_state_dict(torch.load('ecgresnet.pth'))`

## Disclaimer
For research and educational purposes only. Not validated for clinical use.
