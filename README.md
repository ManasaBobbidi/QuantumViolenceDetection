# AI Surveillance System for Weapon & Violence Detection

## Overview

This project implements an **AI-powered real-time surveillance system** capable of detecting:

- Humans
- Weapons (knife, scissors, gun, pistol, rifle)
- Violent activity

The system processes **live CCTV or webcam feeds** and automatically triggers alerts when suspicious activity is detected.

It combines **classical deep learning**, **spatiotemporal analysis**, and **quantum-inspired classification** to improve threat detection accuracy.

---

# Key Features

- Real-time CCTV monitoring
- Human presence filtering
- Weapon detection using YOLOv8
- Violence detection using 3D CNN
- Quantum feature evaluation using PennyLane
- Telegram alert system with screenshot evidence
- WhatsApp alert system with image notifications
- Audio buzzer alerts
- Multi-threaded processing for high performance
- Low latency detection pipeline

---

# System Architecture

```
Camera Feed
     │
     ▼
Frame Preprocessing
     │
     ▼
Human Detection (MobileNet-SSD)
     │
     ├── No Human → Skip Frame
     │
     ▼
Weapon Detection (YOLOv8)
     │
     ▼
Frame Sequence Buffer
     │
     ▼
Violence Detection (3D CNN)
     │
     ▼
Quantum Risk Evaluation
     │
     ▼
Alert Decision System
     │
     ▼
Alert Trigger
 ├── Buzzer Sound
 ├── Screenshot Saved
 ├── Telegram Notification
 └── WhatsApp Notification
```

---

# Project Structure

```
project_root/
│
├── main.py
│
├── MobileNetSSD_deploy.prototxt
├── MobileNetSSD_deploy.caffemodel
│
├── detection/
│   ├── human_detector.py
│   └── weapon_detector.py
│
├── models/
│   ├── c3d_model.py
│   └── quantum_classifier.py
│
├── utils/
│   ├── preprocessing.py
│   └── alert_system.py
│
├── alerts/
│   └── screenshots/
│
└── requirements.txt
```

---

# Modules Explanation

## main.py

Main controller that orchestrates the entire surveillance pipeline.

Responsibilities:

- Start camera capture thread
- Run human detection
- Run weapon detection
- Perform violence analysis
- Evaluate quantum risk score
- Trigger alerts
- Display processed video

---

# Detection Modules

## HumanDetector (MobileNet-SSD)

Location:

```
detection/human_detector.py
```

Purpose:

Detects whether a **person exists in the frame**.

Why this is important:

Weapon detection runs **only if a person is present**, which reduces:

- CPU usage
- False positives
- unnecessary inference

Model used:

```
MobileNet-SSD (Caffe)
```

---

## WeaponDetector (YOLOv8)

Location:

```
detection/weapon_detector.py
```

Uses **two YOLO models**

```
yolov8m.pt
yolov8n.pt
```

Detects:

```
knife
scissors
gun
pistol
rifle
firearm
```

Output format:

```
(x1, y1, x2, y2, class_name, confidence)
```

---

# Violence Detection

Location:

```
models/c3d_model.py
```

Uses a **3D Convolutional Neural Network (C3D)** to analyze **temporal motion patterns** across multiple frames.

Input:

```
50 sequential frames
```

Purpose:

Detect violent motion patterns such as:

- fighting
- aggressive movements
- sudden abnormal activity

---

# Quantum Threat Classifier

Location:

```
models/quantum_classifier.py
```

Uses **PennyLane quantum simulation**.

Quantum circuit:

- 4 qubits
- rotation gates
- PauliZ measurement

The classifier evaluates **risk probability** from extracted features.

Features used:

```
confidence
bounding box ratio
violence signal
frame sequence position
```

Output:

```
0 → safe
1 → high threat probability
```

---

# Alert System

Location:

```
utils/alert_system.py
```

When a threat is detected the system triggers:

### Buzzer

Generated using a synthetic waveform.

### Screenshot Capture

Saved to:

```
alerts/screenshots/
```

### Telegram Notification

Screenshot sent to a configured Telegram bot using **Telegram Bot API**.

### WhatsApp Notification

Screenshot sent using **WhatsApp Web automation**.

The system automatically:

- opens WhatsApp Web
- sends the screenshot
- attaches an alert caption

Example alert message:

```
⚠ Weapon Detected!
```

---

# Frame Preprocessing

Location:

```
utils/preprocessing.py
```

Operations:

```
Resize
Gaussian blur
Normalization
```

Improves stability and detection consistency.

---

# Installation

## Install Python Dependencies

```
pip install -r requirements.txt
```

---

# Required Packages

```
ultralytics
opencv-python
torch
torchvision
pygame
numpy
requests
pennylane
pywhatkit
pyautogui
pywin32
```

---

# Download Required Models

### YOLO Models

Automatically downloaded by Ultralytics when first run.

```
yolov8m.pt
yolov8n.pt
```

---

### MobileNet SSD

Place these files in the project root:

```
MobileNetSSD_deploy.prototxt
MobileNetSSD_deploy.caffemodel
```

---

# Running the System

Run the main application:

```
python main.py
```

Press **Q** to exit the program.

---

# Example Output

When a weapon is detected:

```
⚠ ALERT: knife detected (0.72)
```

Actions performed:

```
Buzzer sound
Screenshot saved
Telegram alert sent
WhatsApp alert sent
```

---

# Alerts Storage

Screenshots are stored in:

```
alerts/screenshots/
```

Example:

```
alerts/screenshots/alert_153012.jpg
```

---

# Performance Optimizations

The system uses several optimizations:

Multi-threaded processing

```
Capture thread
Detection thread
Display thread
```

Queue-based frame handling

GPU acceleration when available

Reduced redundant detections using cooldown logic

---

# Technologies Used

```
Python
OpenCV
PyTorch
Ultralytics YOLOv8
MobileNet SSD
3D CNN
PennyLane Quantum Computing
Telegram Bot API
WhatsApp Web Automation
```

---

# Future Improvements

Possible upgrades include:

- Custom trained weapon dataset
- Advanced firearm detection models
- Multi-camera support
- Edge deployment (Jetson / Raspberry Pi)
- Distributed monitoring system
- Real quantum hardware integration

---

# Security Applications

This system can be used for:

```
Public surveillance
Smart city monitoring
Campus security
Airport security
Retail theft detection
Violence detection systems
```

---

# Author

**Manasa Bobbidi & Team**

---

# License

For research and educational use.