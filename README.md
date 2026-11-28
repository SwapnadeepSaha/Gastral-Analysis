# Pathogenic Gut Activity Detection from Digestive Acoustic Analysis

An audio-based healthcare research prototype that analyzes digestive/bowel sound recordings using Python and audio signal processing techniques to provide an experimental classification of gut activity.

## 1. Project Overview

**Pathogenic Gut Activity Detection from Digestive Acoustic Analysis** is a web-based application designed to analyze digestive sound recordings and identify acoustic patterns that may be associated with abnormal gut activity.

The application accepts WAV audio files, processes the recordings, extracts relevant acoustic features, and generates visual representations of the audio signal. Based on the extracted features, it provides an experimental classification of gut activity.

## 2. Objectives

- Analyze digestive and bowel sound recordings.
- Apply audio preprocessing and noise filtering.
- Extract important acoustic features from audio signals.
- Generate waveform and Mel-spectrogram visualizations.
- Provide an experimental classification of gut activity.
- Develop a simple and user-friendly web interface.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Flask | Web application backend |
| Librosa | Audio processing and feature extraction |
| NumPy | Numerical computations |
| SciPy | Butterworth bandpass filtering |
| Matplotlib | Audio visualization |
| HTML, CSS, JavaScript | Frontend development |

## 4. Key Features

- **Audio Upload:** Upload digestive sound recordings in WAV format.
- **Audio Preprocessing:** Convert recordings to mono and apply a 20–1000 Hz Butterworth bandpass filter.
- **Feature Extraction:** Extract MFCC, Zero Crossing Rate, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, Spectral Flatness, RMS Energy, and estimated Tempo.
- **Gut Activity Classification:** Apply a rule-based scoring mechanism to classify recordings.
- **Waveform Visualization:** Display the audio signal's amplitude over time.
- **Mel-Spectrogram:** Visualize the frequency and energy distribution of the audio.
- **Risk Indication:** Display Low, Moderate, or High Risk categories based on the experimental scoring system.

## 5. System Workflow

1. User uploads a digestive sound recording in WAV format.
2. The Flask backend receives and validates the audio file.
3. Librosa loads and processes the recording.
4. A Butterworth bandpass filter is applied.
5. Acoustic features are extracted from the filtered audio.
6. The rule-based classifier calculates an experimental score.
7. The system generates waveform and Mel-spectrogram images.
8. Results and visualizations are returned to the frontend.
9. The temporary uploaded audio file is deleted.

## 6. Project Structure

```text
Pathogenic-Gut-Activity-Detection/
│
├── app.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   ├── js/
│   │   └── script.js
│   │
│   └── outputs/
│
├── uploads/
│
├── requirements.txt
│
└── README.md
```

## 7. Audio Features Extracted

| Feature | Description |
|---|---|
| MFCC | Represents the spectral characteristics of audio |
| ZCR | Measures the rate of signal sign changes |
| Spectral Centroid | Indicates the spectral centre of gravity |
| Spectral Bandwidth | Measures the spread of frequency components |
| Spectral Rolloff | Represents the frequency below which most spectral energy is concentrated |
| Spectral Flatness | Measures how noise-like or tone-like a signal is |
| RMS Energy | Measures the average signal energy |
| Tempo | Estimates rhythmic characteristics of the recording |

## 8. Classification Output

The current implementation uses a manually defined rule-based scoring mechanism.

It provides two possible classification results:

- **Normal Gut Activity**
- **Suspected Pathogenic Activity**

It also displays:
- Experimental confidence-like score.
- Risk category.
- Numerical classification score.

The scoring mechanism is designed as an initial demonstration and can later be replaced with a trained machine-learning or deep-learning model.

## 9. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
```

### Step 2: Navigate to the Project Folder

```bash
cd Pathogenic-Gut-Activity-Detection
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a `requirements.txt` file, install the main packages:

```bash
pip install Flask librosa numpy matplotlib scipy
```

### Step 5: Run the Application

```bash
python app.py
```

### Step 6: Open in Browser

Visit:

```text
http://127.0.0.1:5000/
```

Upload a WAV recording to begin the analysis.

## 10. Limitations

- The current classifier uses predefined rules rather than a trained machine-learning model.
- Classification thresholds are experimental and have not been clinically validated.
- Audio quality, background noise, and recording conditions may affect extracted features.
- The system currently supports WAV audio files only.
- The application is intended for academic research and demonstration, not medical diagnosis.

## 11. Future Enhancements

- Implement a trained CNN-based classification model.
- Improve classification using a larger and more diverse labelled dataset.
- Explore advanced audio features such as Gammatone Frequency Cepstral Coefficients (GFCC).
- Improve robustness against background noise.
- Add model evaluation using accuracy, precision, recall, F1-score, and confusion matrix.
- Explore explainable AI techniques to understand model predictions.
- Optimize the application for efficient inference.

## 12. Sustainable Computing Relevance

The project explores the use of digital audio processing and computationally efficient approaches for healthcare-related analysis.

Future optimization of feature extraction and model architecture could reduce computational requirements and support deployment on resource-constrained systems.

## 13. Disclaimer

This application is an academic research prototype. Its classifications are experimental and must not be interpreted as medical diagnoses or substitutes for professional healthcare evaluation.

## 14. Contributors

- Swapnadeep Saha
- Shaurya Saxena

---

**Project:** Pathogenic Gut Activity Detection from Digestive Acoustic Analysis

**Domain:** Artificial Intelligence, Machine Learning, Healthcare Technology and Audio Signal Processing
