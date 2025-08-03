# 🎯 Face Recognition Attendance System

<!-- ![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg) -->

An advanced **Face Recognition Attendance System with strong Anti-Spoofing capabilities**, demoed on **MacBook M2 Pro**. On the first run, the system needs to download the model weights, which may take some time — this is expected. Subsequent runs will be much faster due to cached files. The system can defend against sophisticated spoofing attacks such as deepfake, masks, and presentation attacks. To be honest, I'm not quite sure why I built this, especially since the underlying model is a lightweight one – **Featurenet**, which is not particularly strong. Better try next time! Deepfake and depth estimation remain highly dependent on the use of specialized webcams, not just the model itself. And you may notice that the interface contains a mix of English and Vietnamese — that’s not a bug, it’s simply because I was too lazy to synchronize them properly !

## ✨ Key Features

- 🔍 **High-accuracy face recognition** with RetinaFace + ArcFace
- ⚡ **Real-time processing**, optimized for Apple Silicon
- 🌐 **Interactive web interface** built with Streamlit
- 🚀 **RESTful API** powered by FastAPI
- 📊 **Dashboard** for management and monitoring
- 💾 Integrated **SQLite database**

## 🚀 Quick Start

### System Requirements
- **Python 3.8+**
- **macOS (Apple Silicon)** or **Linux/Windows**
- **Camera/Webcam**
- **16GB RAM**

### Step 1: Clone the repository
```bash
git clone https://github.com/baeGil/Face-Recognition-demo.git
cd face-attendance
```

### Step 2: Create a virtual environment
```bash
python3 -m venv venv

# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Launch the system
```bash
python run.py
```

🎉 **Done!** The system will automatically open:
- 🎨 **Frontend UI**: http://localhost:8501  
- 🚀 **Backend API**: http://localhost:8000  
- 📚 **API Documentation**: http://localhost:8000/docs

## 📖 User Guide

### 1. 👥 Employee Management

#### Add a New Employee:
1. Go to the **"Employee Management"** tab
2. Enter **Name** and **Employee ID**
3. Upload a **clear facial photo** (with one face only)
4. Click **"Add Employee"**

> ⚠️ **Note**: Image must be clear, well-lit, and contain only one face

#### View Employee List:
- Use the **"View Employees"** tab
- Click the **🗑️** icon to delete an employee (confirmation required)

### 2. 📊 Dashboard

The dashboard displays:
- ✅ **System status**
- 👥 **Total number of employees**
- 📋 **10 latest attendance records**
- ⏰ **Last updated time**

### 3. 📹 Real-time Attendance

1. Navigate to the **"Real-time Check"** tab
2. Click **"Start Processing"** to enable `Enhanced mode`
3. Click **"Start"** to activate the camera (you can choose the device)
4. Face the camera (note: the camera is flipped)
5. The system will automatically:
   - 🔍 Detect the face
   - 👤 Identify the person
   - ✅ Record the attendance

#### Result:
- **✅ Real Face**: Genuine face detected
- **🚫 Spoofing Detected**: Spoofing attempt detected
- **👤 Name + Employee ID**: Successful recognition
- **❓ Unknown Person**: Unrecognized face

### 4. 📊 Attendance History

1. Go to the **"Attendance Records"** tab
2. Select a **date**
3. (Optional) Filter by **employee**
4. Select **number of records**
5. Click **"Load Records"**

**Features:**
- 📥 **Download CSV**
- 📈 **Confidence score statistics**
- 🔍 **Filter by date/employee**

## 🔧 Configuration

### Environment Variables
```bash
# Database
DATABASE_URL=sqlite:///./data/attendance.db

# API Settings  
API_HOST=0.0.0.0
API_PORT=8000

# Frontend
STREAMLIT_PORT=8501
```

## 🛡️ Anti-Spoofing Technology

### Multi-Modal Approaches:

1. **🎨 RGB Analysis**
   - Analyzes texture patterns
   - Detects printed photos/screens
   - Based on EfficientNet backbone

2. **📏 Depth Estimation** 
   - Estimates 3D face depth
   - Detects flat surfaces/masks
   - Neural network regression

3. **🎬 Motion Analysis**
   - Analyzes natural facial motion
   - LSTM-based temporal consistency
   - Detects replay videos

4. **👁️ Liveness Detection**
   - Eye blink detection
   - Micro-expression analysis
   - Behavioral biometrics

5. **🔍 Texture Analysis**
   - Laplacian variance (blur)
   - Local Binary Patterns (LBP)
   - Surface reflectance patterns

### Confidence Scores:
- **> 0.9**: Very safe
- **0.7–0.9**: Safe  
- **0.5–0.7**: Warning
- **< 0.5**: Dangerous (rejected)

## 🤝 Contributing

1. **Fork** the repository  
2. **Create** a feature branch: `git checkout -b feature/amazing-feature`
3. **Commit** your changes: `git commit -m 'Add amazing feature'`
4. **Push** the branch: `git push origin feature/amazing-feature`  
5. **Open** a Pull Request

## 🏆 Acknowledgments

- The **InsightFace** team for excellent face recognition models
- **AIO2025** for supporting the pipeline design and optimization
- Open-source computer vision community
- Research papers and academic references on related technologies

---
**⭐ If you find this project useful, please give us a star!**