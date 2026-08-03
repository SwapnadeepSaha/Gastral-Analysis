import os
import uuid
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, render_template, url_for
from werkzeug.utils import secure_filename
from scipy.signal import butter, filtfilt
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ─── Configuration ──────────────────────────────────────────────────────────
UPLOAD_FOLDER   = os.path.join(os.path.dirname(__file__), 'uploads')
OUTPUT_FOLDER   = os.path.join(os.path.dirname(__file__), 'static', 'outputs')
ALLOWED_EXT     = {'wav'}
MAX_CONTENT_LEN = 50 * 1024 * 1024   # 50 MB

app.config['UPLOAD_FOLDER']   = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LEN

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ─── Helpers ─────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


def apply_bandpass(y, sr, low=20, high=1000):
    """Bandpass filter relevant to gut-sound frequencies (20–1000 Hz)."""
    nyq = sr / 2.0
    b, a = butter(4, [low / nyq, min(high / nyq, 0.99)], btype='band')
    return filtfilt(b, a, y)


def extract_features(y, sr):
    """Extract a rich set of audio features for classification."""
    # MFCCs
    mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean   = np.mean(mfcc, axis=1)
    mfcc_std    = np.std(mfcc,  axis=1)

    # Spectral features
    zcr         = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    centroid    = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bandwidth   = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    rolloff     = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    flatness    = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    # RMS energy & tempo
    rms         = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _    = librosa.beat.beat_track(y=y, sr=sr)
    tempo       = float(tempo)

    return {
        'mfcc_mean'  : mfcc_mean.tolist(),
        'mfcc_std'   : mfcc_std.tolist(),
        'zcr'        : zcr,
        'centroid'   : centroid,
        'bandwidth'  : bandwidth,
        'rolloff'    : rolloff,
        'flatness'   : flatness,
        'rms'        : rms,
        'tempo'      : tempo,
    }


def classify_gut_activity(features, duration):
    """
    Rule-based demo classifier simulating ML model output.
    In a production system, replace this with a trained sklearn model.
    """
    score = 0.0

    # High zero-crossing rate → irregular / pathogenic
    if features['zcr'] > 0.08:
        score += 25
    elif features['zcr'] > 0.04:
        score += 10

    # High spectral centroid → higher-frequency activity
    if features['centroid'] > 2000:
        score += 20
    elif features['centroid'] > 1000:
        score += 8

    # High spectral flatness → noise-like (irregular bursts)
    if features['flatness'] > 0.15:
        score += 20
    elif features['flatness'] > 0.05:
        score += 7

    # High RMS → strong activity
    if features['rms'] > 0.1:
        score += 15
    elif features['rms'] > 0.03:
        score += 5

    # MFCC variance: large spread → complex / abnormal pattern
    mfcc_var = float(np.var(features['mfcc_mean']))
    if mfcc_var > 500:
        score += 15
    elif mfcc_var > 100:
        score += 7

    # Duration heuristic: very short (<1 s) or very long (>30 s)
    if duration < 1.0 or duration > 30.0:
        score += 5

    # Clamp to [0, 100]
    score = min(score, 100)

    # Map score → class & confidence
    if score >= 55:
        label      = "Suspected Pathogenic Activity"
        confidence = round(50 + (score - 55) * (49 / 45), 1)
        confidence = min(confidence, 99.0)
        risk       = "High Risk" if score >= 75 else "Moderate Risk"
        risk_level = 3 if score >= 75 else 2
    else:
        label      = "Normal Gut Activity"
        confidence = round(50 + (55 - score) * (49 / 55), 1)
        confidence = min(confidence, 99.0)
        risk       = "Low Risk"
        risk_level = 1

    return {
        'label'      : label,
        'confidence' : confidence,
        'risk'       : risk,
        'risk_level' : risk_level,
        'score'      : round(score, 1),
    }


def generate_waveform(y, sr, uid):
    """Generate and save a waveform PNG, return web path."""
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    times = np.linspace(0, len(y) / sr, num=len(y))
    ax.plot(times, y, color='#00d4ff', linewidth=0.6, alpha=0.85)
    ax.fill_between(times, y, alpha=0.15, color='#00d4ff')
    ax.set_xlabel('Time (s)', color='#8b949e', fontsize=10)
    ax.set_ylabel('Amplitude', color='#8b949e', fontsize=10)
    ax.set_title('Raw Waveform', color='#e6edf3', fontsize=12, pad=10)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.grid(True, color='#21262d', linewidth=0.5, linestyle='--')
    plt.tight_layout()
    fname = f'waveform_{uid}.png'
    fig.savefig(os.path.join(OUTPUT_FOLDER, fname), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return fname


def generate_spectrogram(y, sr, uid):
    """Generate and save a Mel-spectrogram PNG, return web path."""
    fig, ax = plt.subplots(figsize=(10, 4), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    D = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=4000),
        ref=np.max
    )
    img = librosa.display.specshow(
        D, sr=sr, x_axis='time', y_axis='mel',
        fmax=4000, ax=ax, cmap='inferno'
    )
    cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB')
    cbar.ax.tick_params(colors='#8b949e')
    ax.set_xlabel('Time (s)', color='#8b949e', fontsize=10)
    ax.set_ylabel('Frequency (Hz)', color='#8b949e', fontsize=10)
    ax.set_title('Mel-Spectrogram', color='#e6edf3', fontsize=12, pad=10)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    plt.tight_layout()
    fname = f'spectrogram_{uid}.png'
    fig.savefig(os.path.join(OUTPUT_FOLDER, fname), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return fname


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'audio' not in request.files:
        return jsonify({'error': 'No file part in request.'}), 400

    file = request.files['audio']

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload a .wav file.'}), 400

    uid      = uuid.uuid4().hex[:10]
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{uid}_{filename}')
    file.save(filepath)

    try:
        # Load audio
        y, sr = librosa.load(filepath, sr=None, mono=True)
        duration = librosa.get_duration(y=y, sr=sr)

        # Apply gut-frequency bandpass filter
        try:
            y_filtered = apply_bandpass(y, sr)
        except Exception:
            y_filtered = y   # fallback if filter fails (e.g. very short clip)

        # Feature extraction
        features = extract_features(y_filtered, sr)

        # Prediction
        prediction = classify_gut_activity(features, duration)

        # Visualisations
        waveform_file  = generate_waveform(y, sr, uid)
        spectro_file   = generate_spectrogram(y, sr, uid)

        return jsonify({
            'filename'       : filename,
            'duration'       : round(duration, 2),
            'sample_rate'    : sr,
            'waveform_url'   : url_for('static', filename=f'outputs/{waveform_file}'),
            'spectrogram_url': url_for('static', filename=f'outputs/{spectro_file}'),
            'prediction'     : prediction,
            'features'       : {
                'zcr'        : round(features['zcr'],       6),
                'centroid'   : round(features['centroid'],  2),
                'bandwidth'  : round(features['bandwidth'], 2),
                'rolloff'    : round(features['rolloff'],   2),
                'flatness'   : round(features['flatness'],  6),
                'rms'        : round(features['rms'],       6),
                'tempo'      : round(features['tempo'],     2),
            },
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
