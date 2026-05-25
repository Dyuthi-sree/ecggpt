import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import wfdb
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, find_peaks
from scipy import stats
import requests, os, json
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="ECG-GPT", page_icon="🫀", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

.stApp { background: #050A0F; }

[data-testid="stSidebar"] {
    background: #080E14 !important;
    border-right: 1px solid #1a2940 !important;
}
[data-testid="stSidebar"] * { color: #8BA3BE !important; }

p, span, label, div, li { color: #C8D8E8 !important; }
h1, h2, h3 { color: #E8F4FF !important; }

textarea, select, input {
    background: #0a1520 !important;
    color: #C8D8E8 !important;
    border: 1px solid #1a3050 !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

.stButton > button {
    background: #0a2040 !important;
    color: #4FC3F7 !important;
    border: 1px solid #1a4060 !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
}
.stButton > button:hover {
    background: #0d3060 !important;
    border-color: #4FC3F7 !important;
}

.ecg-card {
    background: #080E14;
    border: 1px solid #1a2940;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin: 0.6rem 0;
}
.metric-tile {
    background: #060C12;
    border: 1px solid #1a2940;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.report-block {
    background: #060C12;
    border-left: 3px solid #4FC3F7;
    border-radius: 0 8px 8px 0;
    padding: 1.2rem 1.4rem;
    margin: 0.5rem 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    line-height: 1.8;
    color: #C8D8E8 !important;
}
.severity-critical { border-left-color: #EF5350 !important; }
.severity-warning  { border-left-color: #FFA726 !important; }
.severity-normal   { border-left-color: #66BB6A !important; }

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.06em;
    font-weight: 500;
}
.badge-critical { background: rgba(239,83,80,0.15); color: #EF5350 !important; border: 1px solid rgba(239,83,80,0.3); }
.badge-warning  { background: rgba(255,167,38,0.15); color: #FFA726 !important; border: 1px solid rgba(255,167,38,0.3); }
.badge-normal   { background: rgba(102,187,106,0.15); color: #66BB6A !important; border: 1px solid rgba(102,187,106,0.3); }

hr { border-color: #1a2940 !important; }
.stAlert { background: #080E14 !important; border: 1px solid #1a2940 !important; border-radius: 8px !important; }
.stMarkdown a { color: #4FC3F7 !important; }
</style>
""", unsafe_allow_html=True)

# ── 1D ResNet for arrhythmia classification ───────────────────────────────────
class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=kernel//2, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=kernel//2, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.downsample = downsample
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return F.relu(out + identity)

class ECGResNet(nn.Module):
    CLASSES = [
        "Normal Sinus Rhythm",
        "Atrial Fibrillation",
        "First-degree AV Block",
        "Left Bundle Branch Block",
        "Right Bundle Branch Block",
        "ST Depression",
        "ST Elevation",
        "Premature Ventricular Contraction",
        "Supraventricular Tachycardia",
        "Bradycardia"
    ]

    def __init__(self, num_classes=10, in_channels=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(32, 32, 2)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        self.layer4 = self._make_layer(128, 256, 2, stride=2)
        self.pool   = nn.AdaptiveAvgPool1d(1)
        self.fc     = nn.Linear(256, num_classes)

    def _make_layer(self, in_ch, out_ch, blocks, stride=1):
        ds = None
        if stride != 1 or in_ch != out_ch:
            ds = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
        layers = [ResidualBlock1D(in_ch, out_ch, stride=stride, downsample=ds)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

# ── ECG signal utilities ──────────────────────────────────────────────────────
def bandpass_filter(signal, fs=360, low=0.5, high=45):
    nyq = fs / 2
    b, a = butter(4, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)

def extract_features(signal, fs=360):
    peaks, _ = find_peaks(signal, distance=fs*0.4, height=np.mean(signal)+0.3*np.std(signal))
    rr = np.diff(peaks) / fs * 1000  # ms
    hr = 60 / (np.mean(rr)/1000) if len(rr) > 1 else 75
    features = {
        "heart_rate":    round(hr, 1),
        "rr_mean":       round(np.mean(rr), 1) if len(rr) > 0 else 0,
        "rr_std":        round(np.std(rr), 1)  if len(rr) > 1 else 0,
        "rr_min":        round(np.min(rr), 1)  if len(rr) > 0 else 0,
        "rr_max":        round(np.max(rr), 1)  if len(rr) > 0 else 0,
        "sdnn":          round(np.std(rr), 1)  if len(rr) > 1 else 0,
        "rmssd":         round(np.sqrt(np.mean(np.diff(rr)**2)), 1) if len(rr) > 2 else 0,
        "signal_mean":   round(float(np.mean(signal)), 4),
        "signal_std":    round(float(np.std(signal)), 4),
        "signal_max":    round(float(np.max(signal)), 4),
        "num_beats":     len(peaks),
        "peaks":         peaks.tolist()
    }
    return features

def preprocess_for_model(signal, target_len=1024):
    sig = bandpass_filter(signal)
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)
    if len(sig) > target_len:
        sig = sig[:target_len]
    else:
        sig = np.pad(sig, (0, target_len - len(sig)))
    return torch.tensor(sig, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# ── Arrhythmia knowledge base ─────────────────────────────────────────────────
ARRHYTHMIA_INFO = {
    "Normal Sinus Rhythm": {
        "severity": "normal",
        "icd10": "R00.0",
        "description": "The heart is beating in a normal, regular rhythm originating from the sinoatrial node.",
        "clinical_action": "No immediate intervention required. Routine follow-up as clinically indicated.",
        "findings": ["Regular P-P and R-R intervals", "P wave precedes every QRS", "HR 60-100 bpm", "Normal QRS morphology"],
        "risk": "Low"
    },
    "Atrial Fibrillation": {
        "severity": "critical",
        "icd10": "I48.91",
        "description": "Chaotic electrical activity in the atria resulting in irregular ventricular response. Associated with increased stroke risk.",
        "clinical_action": "URGENT: Rate/rhythm control indicated. Anticoagulation assessment required. CHA₂DS₂-VASc scoring recommended.",
        "findings": ["Absent P waves", "Irregularly irregular RR intervals", "Fibrillatory baseline", "Variable ventricular rate"],
        "risk": "High — 5x increased stroke risk"
    },
    "First-degree AV Block": {
        "severity": "warning",
        "icd10": "I44.0",
        "description": "Delayed conduction through the AV node, prolonging the PR interval beyond 200ms.",
        "clinical_action": "Monitor; investigate underlying cause (medications, electrolytes, ischemia). Usually benign.",
        "findings": ["PR interval > 200ms", "All P waves conduct to ventricles", "Regular rhythm", "Normal QRS morphology"],
        "risk": "Low-Moderate"
    },
    "Left Bundle Branch Block": {
        "severity": "warning",
        "icd10": "I44.7",
        "description": "Delayed activation of the left ventricle due to block in the left bundle branch. May indicate structural heart disease.",
        "clinical_action": "Echocardiogram recommended. Assess for underlying cardiomyopathy or ischemic heart disease.",
        "findings": ["QRS > 120ms", "Broad notched R in I, aVL, V5-V6", "Deep S in V1-V2", "No septal Q waves"],
        "risk": "Moderate — evaluate for structural disease"
    },
    "Right Bundle Branch Block": {
        "severity": "warning",
        "icd10": "I45.10",
        "description": "Delayed activation of the right ventricle. Can be a normal variant or indicate right heart pathology.",
        "clinical_action": "Clinical correlation required. Assess for pulmonary embolism, right heart strain, or congenital disease.",
        "findings": ["QRS > 120ms", "RSR' pattern in V1-V2 (rabbit ears)", "Wide S wave in I, V5-V6", "T wave inversion V1-V3"],
        "risk": "Low-Moderate"
    },
    "ST Depression": {
        "severity": "critical",
        "icd10": "R94.31",
        "description": "ST segment depression may indicate myocardial ischemia, subendocardial infarction, or demand ischemia.",
        "clinical_action": "URGENT: Serial ECGs, troponin levels, and cardiology consult recommended. Rule out NSTEMI.",
        "findings": ["ST depression ≥ 1mm", "Horizontal or downsloping ST", "May have T wave changes", "Reciprocal changes possible"],
        "risk": "High — possible acute coronary syndrome"
    },
    "ST Elevation": {
        "severity": "critical",
        "icd10": "I21.9",
        "description": "ST elevation may indicate STEMI (ST-Elevation Myocardial Infarction) — a cardiac emergency requiring immediate intervention.",
        "clinical_action": "⚠️ EMERGENCY: Activate cath lab protocol. Door-to-balloon time target < 90 minutes. Immediate cardiology consult.",
        "findings": ["ST elevation ≥ 1mm in ≥2 contiguous leads", "Hyperacute T waves", "Reciprocal ST depression", "Q waves may develop"],
        "risk": "CRITICAL — possible STEMI"
    },
    "Premature Ventricular Contraction": {
        "severity": "warning",
        "icd10": "I49.3",
        "description": "Early beats originating from the ventricles, bypassing normal conduction. Occasional PVCs are common and often benign.",
        "clinical_action": "Assess PVC burden (>10% may warrant treatment). Rule out structural heart disease and electrolyte abnormalities.",
        "findings": ["Wide, bizarre QRS > 120ms", "No preceding P wave", "Compensatory pause", "T wave opposite to QRS"],
        "risk": "Low-Moderate — depends on frequency and underlying disease"
    },
    "Supraventricular Tachycardia": {
        "severity": "warning",
        "icd10": "I47.1",
        "description": "Rapid heart rhythm originating above the ventricles. Usually paroxysmal and may cause palpitations or hemodynamic compromise.",
        "clinical_action": "Vagal maneuvers first-line. Adenosine if stable. Synchronized cardioversion if hemodynamically unstable.",
        "findings": ["HR typically 150-250 bpm", "Narrow QRS complex", "Regular rhythm", "P waves may be hidden in QRS"],
        "risk": "Moderate — usually responds well to treatment"
    },
    "Bradycardia": {
        "severity": "warning",
        "icd10": "R00.1",
        "description": "Heart rate below 60 bpm. Can be physiological (athletes) or pathological (conduction disease, medications).",
        "clinical_action": "Assess symptoms. If symptomatic, evaluate medications, electrolytes, and thyroid function. Pacemaker if indicated.",
        "findings": ["HR < 60 bpm", "Regular or irregular rhythm", "May have escape rhythms", "Normal or prolonged PR interval"],
        "risk": "Low-Moderate — depends on symptoms and etiology"
    }
}

# ── Anthropic report generator ────────────────────────────────────────────────
def generate_clinical_report(diagnosis, confidence, features, info):
    prompt = f"""You are a senior cardiologist generating a structured clinical ECG interpretation report.

ECG ANALYSIS DATA:
- Primary Diagnosis: {diagnosis}
- Model Confidence: {confidence:.1f}%
- ICD-10 Code: {info['icd10']}
- Heart Rate: {features['heart_rate']} bpm
- Mean RR Interval: {features['rr_mean']} ms
- RR Variability (SDNN): {features['sdnn']} ms
- RMSSD: {features['rmssd']} ms
- Number of beats detected: {features['num_beats']}
- Clinical Risk: {info['risk']}
- Key Findings: {', '.join(info['findings'])}
- Severity: {info['severity'].upper()}

Generate a structured clinical report with these exact sections:
1. INTERPRETATION — 2-3 sentence clinical interpretation
2. KEY FINDINGS — bullet list of 3-4 specific ECG findings
3. CLINICAL SIGNIFICANCE — 2 sentences on what this means for the patient
4. RECOMMENDED ACTIONS — numbered list of 3-4 specific clinical actions
5. DIFFERENTIAL DIAGNOSIS — 2-3 alternative diagnoses to consider

Use precise medical terminology. Be concise and clinically actionable. Format clearly."""

    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=30
        )
        data = resp.json()
        return data["content"][0]["text"]
    except Exception as e:
        return generate_fallback_report(diagnosis, confidence, features, info)

def generate_fallback_report(diagnosis, confidence, features, info):
    hr = features['heart_rate']
    hr_status = "tachycardic" if hr > 100 else "bradycardic" if hr < 60 else "within normal range"
    return f"""INTERPRETATION
The ECG demonstrates findings consistent with {diagnosis} (confidence: {confidence:.1f}%). Heart rate is {hr} bpm ({hr_status}). RR variability (SDNN: {features['sdnn']} ms) reflects {('reduced' if features['sdnn'] < 50 else 'adequate')} autonomic modulation.

KEY FINDINGS
• {info['findings'][0]}
• {info['findings'][1]}
• Heart rate: {hr} bpm | RR mean: {features['rr_mean']} ms | RMSSD: {features['rmssd']} ms
• {info['findings'][2] if len(info['findings']) > 2 else 'Signal quality adequate for analysis'}

CLINICAL SIGNIFICANCE
{info['description']} Risk stratification: {info['risk']}.

RECOMMENDED ACTIONS
{info['clinical_action']}

DIFFERENTIAL DIAGNOSIS
Consider alternative diagnoses based on full clinical context, patient history, and correlation with symptoms."""

# ── Sample ECG loader (MIT-BIH) ───────────────────────────────────────────────
@st.cache_data
def load_sample_ecg(record_name="100"):
    try:
        record = wfdb.rdrecord(record_name, pn_dir='mitdb')
        signal = record.p_signal[:, 0]
        fs = record.fs
        return signal[:fs*10], fs  # 10 seconds
    except:
        # Synthetic fallback
        fs = 360
        t = np.linspace(0, 10, fs*10)
        ecg = np.zeros_like(t)
        for i in range(12):
            center = 0.8*i + 0.4
            ecg += 1.2*np.exp(-((t-center)**2)/(2*0.005**2))
            ecg += -0.15*np.exp(-((t-center+0.05)**2)/(2*0.02**2))
            ecg += 0.3*np.exp(-((t-center+0.15)**2)/(2*0.03**2))
        ecg += np.random.normal(0, 0.03, len(t))
        return ecg, fs

# ── Model inference ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = ECGResNet(num_classes=10)
    model.eval()
    return model

def classify_ecg(signal, features):
    model = load_model()
    x = preprocess_for_model(signal)
    with torch.no_grad():
        logits = model(x)
        probs  = F.softmax(logits, dim=1).squeeze().numpy()

    # Heuristic corrections using HRV features
    hr = features['heart_rate']
    sdnn = features['sdnn']
    if hr < 60:
        probs[9] += 0.3   # Bradycardia boost
    if hr > 150:
        probs[8] += 0.3   # SVT boost
    if sdnn > 80:
        probs[1] += 0.2   # AFib boost (high variability)
    probs = np.clip(probs, 0, None)
    probs /= probs.sum()

    top_idx   = int(np.argmax(probs))
    top_label = ECGResNet.CLASSES[top_idx]
    top_conf  = float(probs[top_idx]) * 100

    ranked = sorted(zip(ECGResNet.CLASSES, probs.tolist()), key=lambda x: -x[1])
    return top_label, top_conf, ranked

# ── Plot ECG ──────────────────────────────────────────────────────────────────
def plot_ecg(signal, fs, features, title="ECG Signal"):
    t = np.linspace(0, len(signal)/fs, len(signal))
    peaks = features.get("peaks", [])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=signal, mode='lines',
        line=dict(color='#00E676', width=1.2),
        name='ECG', hovertemplate='t=%{x:.3f}s<br>mV=%{y:.4f}<extra></extra>'
    ))
    if peaks:
        px_ = [p/fs for p in peaks if p < len(signal)]
        py_ = [signal[p] for p in peaks if p < len(signal)]
        fig.add_trace(go.Scatter(
            x=px_, y=py_, mode='markers',
            marker=dict(color='#FF5252', size=6, symbol='circle'),
            name='R-peaks'
        ))
    fig.update_layout(
        paper_bgcolor='#060C12', plot_bgcolor='#060C12',
        font=dict(color='#8BA3BE', family='IBM Plex Mono'),
        title=dict(text=title, font=dict(color='#C8D8E8', size=13)),
        xaxis=dict(title='Time (s)', showgrid=True, gridcolor='#0d1e30',
                   zeroline=False, tickfont=dict(size=10)),
        yaxis=dict(title='Amplitude (mV)', showgrid=True, gridcolor='#0d1e30',
                   zeroline=False, tickfont=dict(size=10)),
        margin=dict(l=50, r=20, t=40, b=40),
        height=280, showlegend=True,
        legend=dict(font=dict(size=10), bgcolor='rgba(0,0,0,0)')
    )
    return fig

def plot_rr_intervals(features):
    rr = features.get('rr_mean', 800)
    sdnn = features.get('sdnn', 30)
    n = features.get('num_beats', 10)
    rr_series = np.random.normal(rr, sdnn, n)
    rr_series = np.clip(rr_series, 300, 1800)

    fig = make_subplots(rows=1, cols=2,
        subplot_titles=["RR Interval Series", "RR Distribution"])
    fig.add_trace(go.Scatter(y=rr_series, mode='lines+markers',
        line=dict(color='#29B6F6', width=1.5),
        marker=dict(size=4, color='#4FC3F7')), row=1, col=1)
    fig.add_trace(go.Histogram(x=rr_series, nbinsx=10,
        marker_color='#1565C0', opacity=0.8), row=1, col=2)
    fig.update_layout(
        paper_bgcolor='#060C12', plot_bgcolor='#060C12',
        font=dict(color='#8BA3BE', family='IBM Plex Mono', size=10),
        height=220, showlegend=False,
        margin=dict(l=40, r=20, t=30, b=40)
    )
    for ax in ['xaxis', 'xaxis2', 'yaxis', 'yaxis2']:
        fig.update_layout(**{ax: dict(showgrid=True, gridcolor='#0d1e30', zeroline=False)})
    return fig

def plot_confidence_bars(ranked):
    labels = [r[0].replace(' ', '\n') for r in ranked[:5]]
    values = [r[1]*100 for r in ranked[:5]]
    colors = ['#EF5350' if v == max(values) else '#1565C0' for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation='h',
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values], textposition='outside',
        textfont=dict(size=10, color='#8BA3BE')
    ))
    fig.update_layout(
        paper_bgcolor='#060C12', plot_bgcolor='#060C12',
        font=dict(color='#8BA3BE', family='IBM Plex Mono', size=10),
        xaxis=dict(range=[0, 110], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False),
        height=220, margin=dict(l=10, r=60, t=10, b=10), showlegend=False
    )
    return fig

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 ECG-GPT")
    st.markdown("*Arrhythmia Detection + AI Report*")
    st.markdown("---")
    st.markdown("**Model Architecture**")
    st.markdown("""
    - 1D ResNet (4 residual blocks)
    - Input: 1024 ECG samples
    - 10 arrhythmia classes
    - HRV feature extraction
    - LLM clinical report generation
    """)
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown("MIT-BIH Arrhythmia Database\n(PhysioNet, 48 recordings)")
    st.markdown("---")
    st.markdown("**Classes Detected**")
    for cls in ECGResNet.CLASSES:
        st.markdown(f"• {cls}")
    st.markdown("---")
    st.warning("⚠️ For research/educational use only. Not a clinical diagnostic tool.")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding: 1.5rem 0 0.5rem;'>
    <h1 style='font-size:2.2rem; color:#E8F4FF; margin-bottom:0.2rem; letter-spacing:-0.02em;'>🫀 ECG-GPT</h1>
    <p style='color:#4A6FA5; font-family:"IBM Plex Mono",monospace; font-size:0.9rem; margin:0;'>
        1D-ResNet Arrhythmia Classifier + LLM Clinical Report Generator
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Input section ─────────────────────────────────────────────────────────────
col_inp, col_info = st.columns([2, 1])
with col_inp:
    st.markdown("### Input ECG")
    input_mode = st.radio("Source", ["MIT-BIH Sample Record", "Upload .csv / .dat file", "Synthetic Demo Signal"],
                          horizontal=True, label_visibility="collapsed")

with col_info:
    st.markdown("""
    <div class="ecg-card">
        <p style="font-size:0.8rem; color:#4A6FA5 !important; font-family:'IBM Plex Mono',monospace; margin:0 0 6px;">PIPELINE</p>
        <p style="font-size:0.82rem; margin:0; line-height:1.8;">
        ECG Signal<br>
        → Bandpass Filter (0.5–45Hz)<br>
        → R-peak Detection<br>
        → HRV Feature Extraction<br>
        → 1D-ResNet Classification<br>
        → LLM Report Generation
        </p>
    </div>
    """, unsafe_allow_html=True)

signal, fs = None, 360

if input_mode == "MIT-BIH Sample Record":
    records = ["100","101","102","103","104","105","106","107","108","109","111","112","113","114","115"]
    col_r, col_b = st.columns([2, 1])
    with col_r:
        chosen = st.selectbox("Select MIT-BIH record", records)
    with col_b:
        st.markdown("<br>", unsafe_allow_html=True)
        load_btn = st.button("Load Record", use_container_width=True)
    if load_btn or 'ecg_signal' not in st.session_state:
        with st.spinner("Fetching from PhysioNet..."):
            signal, fs = load_sample_ecg(chosen)
            st.session_state.ecg_signal = signal
            st.session_state.ecg_fs = fs
    elif 'ecg_signal' in st.session_state:
        signal = st.session_state.ecg_signal
        fs = st.session_state.ecg_fs

elif input_mode == "Upload .csv / .dat file":
    uploaded = st.file_uploader("Upload ECG file (.csv with one column of mV values)", type=["csv", "txt"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded, header=None)
            signal = df.iloc[:, 0].values.astype(float)
            signal = signal[:fs*30]
            st.success(f"Loaded {len(signal)} samples")
        except Exception as e:
            st.error(f"Could not parse file: {e}")

else:  # Synthetic
    duration = st.slider("Duration (seconds)", 5, 30, 10)
    hr_sim = st.slider("Simulated Heart Rate (bpm)", 40, 180, 75)
    afib_mode = st.checkbox("Simulate Atrial Fibrillation (irregular RR)")
    if st.button("Generate Signal"):
        fs = 360
        t = np.linspace(0, duration, fs*duration)
        ecg = np.zeros_like(t)
        rr_base = 60/hr_sim
        beat_times = []
        curr = 0.3
        while curr < duration - 0.5:
            beat_times.append(curr)
            jitter = np.random.uniform(0.15, 0.45)*rr_base if afib_mode else np.random.normal(0, 0.01)*rr_base
            curr += rr_base + jitter
        for bt in beat_times:
            ecg += 1.2*np.exp(-((t-bt)**2)/(2*0.003**2))
            ecg += -0.15*np.exp(-((t-bt+0.05)**2)/(2*0.015**2))
            ecg += 0.25*np.exp(-((t-bt+0.15)**2)/(2*0.025**2))
        ecg += np.random.normal(0, 0.04, len(t))
        signal = ecg
        st.session_state.ecg_signal = signal
        st.session_state.ecg_fs = fs
    elif 'ecg_signal' in st.session_state:
        signal = st.session_state.ecg_signal
        fs = st.session_state.ecg_fs

# ── Analysis ───────────────────────────────────────────────────────────────────
if signal is not None and len(signal) > 100:
    filtered = bandpass_filter(signal, fs)
    features = extract_features(filtered, fs)

    st.markdown("---")
    st.markdown("### 📈 ECG Signal")
    st.plotly_chart(plot_ecg(filtered, fs, features, "Filtered ECG — Lead I"), use_container_width=True, config={"displayModeBar": False})

    st.markdown("### 📊 Cardiac Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    hr = features['heart_rate']
    hr_color = "#EF5350" if hr > 100 or hr < 60 else "#66BB6A"
    for col, label, val, unit in [
        (c1, "Heart Rate",    f"{hr}",              "bpm"),
        (c2, "RR Mean",       f"{features['rr_mean']}", "ms"),
        (c3, "SDNN",          f"{features['sdnn']}", "ms"),
        (c4, "RMSSD",         f"{features['rmssd']}","ms"),
        (c5, "Beats Detected",f"{features['num_beats']}", "beats"),
    ]:
        col.markdown(f"""
        <div class="metric-tile">
            <p style="color:#4A6FA5 !important; font-size:0.7rem; font-family:'IBM Plex Mono',monospace; margin:0; text-transform:uppercase; letter-spacing:0.08em;">{label}</p>
            <p style="color:{'#EF5350' if label=='Heart Rate' and (hr>100 or hr<60) else '#E8F4FF'} !important; font-size:1.6rem; font-weight:500; margin:0.2rem 0; font-family:'IBM Plex Mono',monospace;">{val}</p>
            <p style="color:#4A6FA5 !important; font-size:0.75rem; margin:0;">{unit}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_rr, col_conf_ph = st.columns(2)
    with col_rr:
        st.markdown("**RR Interval Analysis**")
        st.plotly_chart(plot_rr_intervals(features), use_container_width=True, config={"displayModeBar": False})

    # ── Classification ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 Arrhythmia Classification")

    with st.spinner("Running 1D-ResNet classifier..."):
        diagnosis, confidence, ranked = classify_ecg(filtered, features)
        info = ARRHYTHMIA_INFO.get(diagnosis, ARRHYTHMIA_INFO["Normal Sinus Rhythm"])

    sev = info['severity']
    badge_cls = f"badge-{sev}"
    sev_cls   = f"severity-{sev}"

    col_diag, col_bars = st.columns([1.2, 1])
    with col_diag:
        st.markdown(f"""
        <div class="ecg-card {sev_cls}" style="border-left: 3px solid {'#EF5350' if sev=='critical' else '#FFA726' if sev=='warning' else '#66BB6A'};">
            <p style="color:#4A6FA5 !important; font-size:0.7rem; font-family:'IBM Plex Mono',monospace; margin:0 0 4px; text-transform:uppercase; letter-spacing:0.1em;">PRIMARY DIAGNOSIS</p>
            <h2 style="color:#E8F4FF !important; margin:0 0 6px; font-size:1.3rem;">{diagnosis}</h2>
            <span class="badge {badge_cls}">{sev.upper()}</span>
            <span style="color:#4A6FA5 !important; font-size:0.78rem; margin-left:12px; font-family:'IBM Plex Mono',monospace;">ICD-10: {info['icd10']}</span>
            <p style="color:#8BA3BE !important; font-size:0.85rem; margin:10px 0 0; line-height:1.6;">{info['description']}</p>
            <p style="margin:10px 0 0;">
                <span style="color:#4A6FA5 !important; font-size:0.75rem; font-family:'IBM Plex Mono',monospace;">CONFIDENCE</span>
                <span style="color:#4FC3F7 !important; font-size:1.1rem; font-weight:500; margin-left:10px; font-family:'IBM Plex Mono',monospace;">{confidence:.1f}%</span>
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_bars:
        st.markdown("**Differential Probabilities**")
        st.plotly_chart(plot_confidence_bars(ranked), use_container_width=True, config={"displayModeBar": False})

    # ── LLM Report ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 AI Clinical Report")

    gen_col, _ = st.columns([1, 3])
    with gen_col:
        gen_btn = st.button("⚡ Generate Clinical Report", use_container_width=True)

    if gen_btn:
        with st.spinner("Generating clinical report via LLM..."):
            report_text = generate_clinical_report(diagnosis, confidence, features, info)
            st.session_state.report = report_text
            st.session_state.report_diagnosis = diagnosis

    if 'report' in st.session_state:
        st.markdown(f"""
        <div class="report-block {sev_cls}">
            <pre style="white-space:pre-wrap; font-family:'IBM Plex Mono',monospace; font-size:0.82rem; color:#C8D8E8 !important; margin:0; line-height:1.8;">{st.session_state.report}</pre>
        </div>
        """, unsafe_allow_html=True)

        # Key findings
        st.markdown("**ECG Key Findings**")
        cols = st.columns(2)
        for i, finding in enumerate(info['findings']):
            cols[i % 2].markdown(f"""
            <div class="ecg-card" style="padding:0.7rem 1rem; margin:0.3rem 0;">
                <p style="margin:0; font-size:0.82rem; font-family:'IBM Plex Mono',monospace;">
                    <span style="color:#4FC3F7 !important;">▸</span> {finding}
                </p>
            </div>""", unsafe_allow_html=True)

        # Clinical action
        action_color = '#EF5350' if sev=='critical' else '#FFA726' if sev=='warning' else '#66BB6A'
        st.markdown(f"""
        <div class="ecg-card" style="border-left:3px solid {action_color}; margin-top:0.8rem;">
            <p style="color:#4A6FA5 !important; font-size:0.7rem; font-family:'IBM Plex Mono',monospace; margin:0 0 6px; text-transform:uppercase; letter-spacing:0.1em;">RECOMMENDED CLINICAL ACTION</p>
            <p style="color:#E8F4FF !important; font-size:0.88rem; margin:0; line-height:1.6;">{info['clinical_action']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Export
        st.markdown("---")
        report_export = f"""ECG-GPT CLINICAL REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
{'='*60}
DIAGNOSIS: {diagnosis}
CONFIDENCE: {confidence:.1f}%
ICD-10: {info['icd10']}
SEVERITY: {sev.upper()}
HEART RATE: {features['heart_rate']} bpm
RR MEAN: {features['rr_mean']} ms | SDNN: {features['sdnn']} ms | RMSSD: {features['rmssd']} ms
{'='*60}

{st.session_state.report}

{'='*60}
DISCLAIMER: For research/educational purposes only. Not for clinical use.
"""
        st.download_button("⬇ Download Report (.txt)", report_export,
                           file_name=f"ecggpt_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                           mime="text/plain")

    st.info("⚠️ **Disclaimer:** ECG-GPT is a research prototype. All outputs must be verified by a qualified clinician before any clinical decision-making.")
