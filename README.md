# 🩺 Skin Disease Tracker & Classifier

An AI-powered web application designed to help users identify potential skin conditions from images using Deep Learning. This project features a robust CNN model backend (FastAPI) and a modern user interface (React).

---

## 🌟 Key Features
- **CNN-Based Classification**: Uses a deep learning model trained on categorized skin disease datasets.
- **FastAPI Backend**: High-performance API for processing images and returning predictions with confidence scores.
- **Modern React Frontend**: Clean and interactive UI (built via Vite) for uploading images.
- **Multi-Class Support**: Detects multiple skin conditions accurately.
- **Real-time Prediction**: Under 1-second inference time.

---

## 🏗 Project Structure
```text
.
├── 📂 AIModel/            # ML Training scripts and model assets
│   ├── dataset/          # Training data (categorized)
│   ├── model.h5          # Trained Keras model
│   ├── labels.json       # Index to Class mapping
│   └── main.py           # Training logic
├── 📂 backend/            # FastAPI server
│   ├── main.py           # API endpoints & model loading
│   └── ...
├── 📂 frontend/           # React + Vite application
│   ├── src/              # UI components and logic
│   └── ...
├── backend.bat           # Utility to start backend
├── frontend.bat          # Utility to start frontend
└── .gitignore            # Git exclusion rules
```

---

## 🚀 Tech Stack
### **AI & Backend**
- **Python 3.10+**
- **FastAPI**: Modern, fast (high-performance) web framework.
- **TensorFlow/Keras**: For building and serving the CNN.
- **Pillow**: Image processing.

### **Frontend**
- **React**: Component-based UI.
- **Vite**: Ultra-fast build tool.

---

## 🛠 Installation & Setup

### 1. Prerequisites
Ensure you have **Python** and **Node.js** installed on your system.

### 2. Backend Setup
```bash
# Navigate to project root
pip install fastapi uvicorn tensorflow pillow
python backend/main.py
# Or use the provided helper
./backend.bat
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
# Or use the root helper
cd ..
./frontend.bat
```

---

## 🤖 Model Details
The underlying model uses **Transfer Learning** (MobileNetV2 architecture) fine-tuned on a skin disease dataset. It performs best on clear, well-lit images of clinical symptoms.

---

## 🤝 Contribution
Developed by **Aditya Srivastava**, **Amish Singh**, and **Tanuj Tulsayan**.

---

## 📜 License
This project is for educational purposes. 

> [!WARNING]
> This application is not a substitute for professional medical advice. Always consult a dermatologist for accurate diagnosis.
