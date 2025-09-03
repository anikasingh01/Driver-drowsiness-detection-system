🚗 Driver Drowsiness Monitoring System

AI-Powered Safety for Smarter Roads

This project implements a real-time Driver Drowsiness Monitoring System using Convolutional Neural Networks (CNN) with VGG19 integration, Haar Cascade classifiers for facial detection, and a PyAlarm alert system for instant notifications. The model is trained on publicly available DDD and MRL Eye Datasets from Kaggle, achieving high accuracy in detecting driver fatigue.

📌 Features

✅ CNN + VGG19 Integration for highly accurate classification of drowsiness.

✅ Haar Cascade Detection for face and eye localization in real time.

✅ Real-Time Monitoring via Webcam.

✅ PyAlarm Alert System that triggers instant alarms when drowsiness is detected.

✅ Trained on multi-datasets (DDD & MRL) ensuring robustness across conditions.

🛠️ Technology Stack

Programming Language: Python

Deep Learning Framework: PyTorch

Computer Vision: OpenCV (for face/eye detection)

Pretrained Model: VGG19 (Transfer Learning)

Alert System: PyAlarm

Datasets: DDD & MRL Eye Dataset (Kaggle)

📂 Dataset

DDD Dataset (Driver Drowsiness Dataset)

MRL Eye Dataset (for eye state detection – open/closed)

Both datasets are preprocessed (resizing, normalization, augmentation) before being used for training and validation.

🔄 Methodology

Data Preprocessing: Image resizing, normalization, and augmentation.

Segmentation: Extracting face and eyes using Haar Cascade Classifiers.

Model Training: CNN with VGG19 as a feature extractor.

Real-Time Monitoring: Webcam feed processed frame-by-frame.

Alert Mechanism: PyAlarm triggers an alarm if drowsiness is detected.

📊 Results

Training Accuracy: 99%

Training Loss: 0.0285%

Validation Accuracy: 98.99%

Validation Loss: 0.42%

The system performs robustly under low-light and long-driving conditions with minimal lag in detection.

🚀 Installation & Usage
Clone Repository:
git clone https://github.com/your-username/driver-drowsiness-monitoring.git
cd driver-drowsiness-monitoring

Install Dependencies :
pip install -r requirements.txt

Run the System:
python drowsiness_detection.py

📌 Example Workflow

System captures real-time video using webcam.

Haar Cascade detects face and eyes.

CNN + VGG19 model classifies the eye state (open/closed).

If eyes remain closed beyond a threshold → Alarm is triggered.

📷 Screenshots

(Add screenshots of real-time detection and alert system here.)

📖 References

Krizhevsky et al., ImageNet Classification with Deep Convolutional Neural Networks.

Simonyan & Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG19).

Kaggle: DDD Dataset & MRL Eye Dataset.
