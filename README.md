# 🏋️ Torch BodyFat Estimator: End-to-End Body Fat Estimation System

> **Status:** Completed ✅  
> **Model:** Neural Network (MLP - PyTorch)  
> **MAE (Mean Absolute Error):** ~2.6%  
> **Full Stack:** Deep Learning + Backend API + Mobile App

**Torch BodyFat Estimator** is a complete End-to-End system that uses **Deep Learning** to estimate body fat with high accuracy, using only simple tape-measure measurements. The project integrates **Data Science (NHANES)**, a **Backend API (FastAPI)** and a **Mobile App (Flutter)** in a modern microservices architecture.

Unlike bioimpedance scales (which are thrown off by hydration) or skinfold calipers (which require a trained technician), this model democratizes accurate body composition assessment, making it accessible through a mobile app.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Flutter](https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white)

---

## 🗂️ Project Structure

```text
torch-bodyfat-estimator/
│
├── data/
│   ├── raw/                     # Raw NHANES data
│   └── processed/               # Cleaned and normalized data
│       └── reference_raw.csv
│
├── models/
│   └── bodyfat_best_model.pth   # Trained model
|
├── notebooks/
│   └── 01_nhanes_eda.ipynb      # Dataset EDA
│
├── src/
│   ├── train.py                 # Training script
│   ├── model.py                 # Neural network architecture
│   ├── dataset.py               # Dataset architecture
│   ├── inference.py             # Inference script
│   └── api.py                   # FastAPI backend
│
├── app_mobile/                  # Flutter app
│   ├── lib/
│   │   └── main.dart            # Main app code
│   ├── pubspec.yaml             # Flutter dependencies
│   └── android/                 # Android settings
│
├── requirements.txt             # Python dependencies
│
└── README.md                    # This file
```

---

## 🛠️ Technologies Used

### 🔹 Machine Learning & Data Science

- **PyTorch:** Deep Learning framework
- **Scikit-learn:** StandardScaler for normalization
- **Pandas:** Data manipulation and analysis
- **NumPy:** Numerical operations

### 🔹 Backend

- **FastAPI:** High-performance asynchronous web framework
- **Uvicorn:** ASGI server
- **Pydantic:** Data validation

### 🔹 Mobile

- **Flutter:** Framework for native mobile development
- **Dart:** Programming language
- **HTTP:** Client for communicating with the API

### 🔹 Tools

- **Git:** Version control
- **Android Studio:** Android SDK and emulator

---

## 🧠 About the Project

### 🔹 Motivation

Accurate assessment of body composition is fundamental for health and fitness, but traditional methods have limitations:

**Problems with Traditional Methods:**
- ⚠️ **Bioimpedance Scales:** Inaccurate due to variations in hydration
- ⚠️ **Skinfold Calipers:** Require a trained technician and are inconsistent
- ⚠️ **DEXA Scan:** The gold standard, but expensive and inaccessible (~R$ 500/exam)

**Our Solution:**
- ✅ **Simple Measurements:** Just a tape measure
- ✅ **High Accuracy:** MAE of ~2.6% (comparable to professional skinfold calipers)
- ✅ **Accessible:** Free mobile app
- ✅ **Based on Real Data:** Trained on NHANES DEXA scans

### 🔹 Dataset: NHANES

The model was trained on real data from **NHANES (National Health and Nutrition Examination Survey)**, a US government program that collects health data on the population.

**Characteristics:**
- 📊 **Source:** National Center for Health Statistics
- 🏥 **Ground Truth:** DEXA Scans (dual-energy X-ray)
- 👥 **Diversity:** Representative sample of the US population
- ✅ **Quality:** Data collected by trained professionals

**Features Used:**
1. 📏 **Weight** (kg)
2. 📐 **Height** (cm)
3. 📊 **Waist Circumference** (cm)
4. 💪 **Arm Circumference** (cm)
5. 🎂 **Age** (years)
6. 👤 **Gender** (binary)

---

## 🏗️ System Architecture

The project follows a **modern microservices architecture**:

```
┌─────────────────────────────────────────────────────────────┐
│                     MOBILE APP (Flutter)                    │
│                Native Android User Interface                │
└───────────────────────────┬─────────────────────────────────┘
                            │
                    HTTP POST /predict
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                   BACKEND API (FastAPI)                     │
│              Asynchronous REST API - Uvicorn                │
└───────────────────────────┬─────────────────────────────────┘
                            │
                  Load Model & Scaler
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                    CORE AI (PyTorch)                        │
│          Trained Feedforward Neural Network (MLP)           │
└───────────────────────────┬─────────────────────────────────┘
                            │
                [Bodyfat % Prediction]
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                DATA PIPELINE (Pandas + Sklearn)             │
│     Cleaning, Normalization (StandardScaler), Validation   │
└───────────────────────────┬─────────────────────────────────┘
                            │
                    [Training Data]
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                   NHANES DATASET                            │
│        DEXA Scan (Ground Truth) + Body Measurements         │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Model Performance

The final model achieved the following results on the **validation set (20% of the data)**:

| Metric | Value | Interpretation |
|---------|-------|---------------|
| **MAE (Mean Absolute Error)** | **~2.6%** | Mean error of 2.6 percentage points |
| **Comparison** | Manual Skinfold Caliper | Outperforms its accuracy in untrained hands |
| **Training Set** | ~80% | ~6,000 samples |
| **Validation Set** | ~20% | ~1,500 samples |

**Interpretation:**
- ✅ **An MAE of 2.6%** means that, on average, the model is off by less than 3 percentage points
- ✅ For someone with 20% actual body fat, the model predicts between 17.4% and 22.6%
- ✅ **Comparable to professional skinfold calipers** (typical MAE of 3-4%)
- ✅ **Better than home bioimpedance scales** (MAE of 5-8%)

**Practical Example:**
```
Input:
- Weight: 75 kg
- Height: 175 cm
- Waist: 85 cm
- Arm: 32 cm
- Age: 30 years
- Gender: Male

Prediction: 18.5% body fat
Actual DEXA: 19.2%
Error: 0.7% (excellent!)
```

---

## ⚙️ How to Run

### 🔹 Prerequisites

- **Python 3.8+**
- **Flutter SDK**
- **Android device** (physical or emulator)

---

### 🔹 1. Backend (API & Model)

**Clone the repository:**

```bash
git clone https://github.com/oalvarobraz/torch-bodyfat-estimator.git
cd torch-bodyfat-estimator
```

**Create and activate the virtual environment:**

```bash
# Create the virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

**Install the dependencies:**

```bash
pip install -r requirements.txt
```

**(Optional) Retrain the model:**

```bash
python -m src.train
```

**Start the API:**

```bash
# Enabled for the local network (reachable from the phone)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://<YOUR_IP>:8000`

**Test the API:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "weight": 75,
    "height": 175,
    "waist": 85,
    "arm": 32,
    "age": 30,
    "gender": 1
  }'
```

---

### 🔹 2. Mobile App (Flutter)

**Find your machine's IP address:**

```bash
# Linux/Mac
ifconfig | grep inet

# Windows
ipconfig
```

Write down your local IP (e.g., `192.168.1.15`)

**Configure the app:**

1. Open `app_mobile/lib/main.dart`
2. Update the variable with your IP:

```dart
Uri.parse('http://YOUR_LOCAL_IP:8000/predict'),
```

**Run the app:**

```bash
cd app_mobile

# Connect your phone via USB (USB Debugging enabled)
flutter devices  # Check that the phone was detected

# Run in release mode (faster)
flutter run --release
```

---

## 🔧 Troubleshooting Common Issues

**Error: Connection Refused / SocketException on Mobile**
1. Make sure the phone and the PC are on the **same Wi-Fi network**.
2. Check that the IP in `main.dart` is correct.
3. Start the API with `host 0.0.0.0`:
   ```bash
      uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
   ```
4. If you are on Android 9+, make sure android:usesCleartextTraffic="true" is set in AndroidManifest.xml.

---

## 📦 Main Dependencies

```text
# Machine Learning
torch>=2.0.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0

# Backend
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.0.0

# Utilities
python-dotenv>=1.0.0
```

**Flutter (pubspec.yaml):**
```yaml
dependencies:
  flutter:
    sdk: flutter
  http: ^1.1.0
  provider: ^6.0.0
```

---

## 🚀 Roadmap: Next Steps

### 🔹 1. Model Improvements

- [ ] Add more features (e.g., thigh circumference)
- [ ] Experiment with deeper architectures
- [ ] Ensemble with classic regression models

### 🔹 2. Feature Expansion

- [ ] Muscle mass estimation
- [ ] BMR (Basal Metabolic Rate) calculation
- [ ] Personalized diet/workout recommendations

### 🔹 3. Mobile Enhancements

- [ ] iOS version (Flutter is already cross-platform)
- [ ] Measurement history
- [ ] Progress-over-time charts
- [ ] Offline mode (on-device model)

### 🔹 4. Production Deployment

- [ ] Containerization with Docker
- [ ] Cloud deployment (AWS/GCP)
- [ ] CI/CD with GitHub Actions
- [ ] Monitoring with Prometheus

---

## ✅ Key Takeaways

- **End-to-End ML:** Complete pipeline from data to mobile app
- **FastAPI:** A modern framework for ML APIs
- **Flutter:** Fast, cross-platform mobile development
- **StandardScaler:** Crucial for neural network performance
- **NHANES Dataset:** The importance of real, high-quality data
- **Microservices:** Clear separation between ML, backend and frontend

---

## 🎯 Conclusion

**Torch BodyFat Estimator** successfully demonstrates building a **complete Machine Learning system**, from model training all the way to delivery through a mobile app.

**Achievements:**
- ✅ Model with an MAE of ~2.6% (comparable to professional methods)
- ✅ High-performance asynchronous API (FastAPI)
- ✅ Native mobile app (Flutter)
- ✅ Scalable microservices architecture

**Impact:**
- 🏋️ Democratizes accurate body composition assessment
- 📱 Accessible via smartphone
- 💰 Free alternative to expensive exams
- 🎯 Foundation for health and fitness services

This project serves as an MLOps and full-stack development **case study**, demonstrating skills in **Data Science, Backend, Mobile and Deployment**.

---

## 📌 Author

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Machine Learning, MLOps and Full-Stack Development**.

---

## 🙏 Acknowledgments

- **NHANES:** National Center for Health Statistics - High-quality data
- **PyTorch Team:** An exceptional Deep Learning framework
- **FastAPI:** A modern, efficient web framework
- **Flutter Team:** Simplified mobile development
- **LLMs (Large Language Models):** Assistance in developing the mobile interface

> **Note on Generative AI:** The mobile interface was developed with the help of LLMs, demonstrating the use of **Generative AI to accelerate Full Stack development**.

---

## 📚 References

1. Centers for Disease Control and Prevention (CDC). National Health and Nutrition Examination Survey (NHANES). https://www.cdc.gov/nchs/nhanes/
2. DEXA Scan: The Gold Standard for Body Composition Assessment. Journal of Clinical Densitometry.
3. FastAPI Documentation. https://fastapi.tiangolo.com/
4. Flutter Documentation. https://flutter.dev/docs

---

## ⚠️ Medical Disclaimer

This project was developed for **educational and demonstration** purposes. It does not replace a professional medical assessment. For health-related decisions, always consult a qualified professional.

**Limitations:**
- ⚠️ Model trained on the US population (may be biased)
- ⚠️ Not clinically validated
- ⚠️ Measurements must be taken correctly for accurate results
