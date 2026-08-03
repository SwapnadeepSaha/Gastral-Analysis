/* ─── script.js ─────────────────────────────────────────────────── */
'use strict';

const audioInput      = document.getElementById('audioInput');
const browseBtn       = document.getElementById('browseBtn');
const filePreview     = document.getElementById('filePreview');
const fileNameEl      = document.getElementById('fileName');
const fileSizeEl      = document.getElementById('fileSize');
const analyzeBtn      = document.getElementById('analyzeBtn');
const analyzeBtnText  = document.getElementById('analyzeBtnText');
const uploadCard      = document.getElementById('uploadCard');
const errorToast      = document.getElementById('errorToast');
const errorMsg        = document.getElementById('errorMsg');
const loadingOverlay  = document.getElementById('loadingOverlay');
const resultsSection  = document.getElementById('resultsSection');

let selectedFile = null;

/* ── Drag & Drop ─────────────────────────────────────────────────── */
uploadCard.addEventListener('dragover', e => {
  e.preventDefault();
  uploadCard.classList.add('drag-over');
});
['dragleave', 'dragend'].forEach(ev =>
  uploadCard.addEventListener(ev, () => uploadCard.classList.remove('drag-over'))
);
uploadCard.addEventListener('drop', e => {
  e.preventDefault();
  uploadCard.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelect(file);
});

/* ── File Input Change ───────────────────────────────────────────── */
audioInput.addEventListener('change', () => {
  if (audioInput.files[0]) handleFileSelect(audioInput.files[0]);
});

function handleFileSelect(file) {
  hideError();
  if (!file.name.toLowerCase().endsWith('.wav')) {
    showError('Please select a valid .wav audio file.');
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    showError('File size exceeds 50 MB limit.');
    return;
  }
  selectedFile = file;
  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = formatBytes(file.size);
  filePreview.style.display = 'block';
}

/* ── Analyze Button ──────────────────────────────────────────────── */
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  await uploadAndAnalyze();
});

async function uploadAndAnalyze() {
  hideError();
  showLoading();

  /* Animate loading steps */
  const steps = document.querySelectorAll('.load-step');
  steps.forEach(s => s.classList.remove('active'));
  let stepIdx = 0;
  const stepTimer = setInterval(() => {
    if (stepIdx < steps.length) {
      steps.forEach(s => s.classList.remove('active'));
      steps[stepIdx].classList.add('active');
      stepIdx++;
    }
  }, 900);

  const formData = new FormData();
  formData.append('audio', selectedFile);

  try {
    const resp = await fetch('/analyze', { method: 'POST', body: formData });
    const data = await resp.json();

    clearInterval(stepTimer);
    hideLoading();

    if (!resp.ok || data.error) {
      showError(data.error || 'An unexpected error occurred.');
      return;
    }

    populateResults(data);
    resultsSection.style.display = 'block';
    setTimeout(() => {
      resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);

  } catch (err) {
    clearInterval(stepTimer);
    hideLoading();
    showError('Network error: could not reach the server.');
  }
}

/* ── Populate Results ────────────────────────────────────────────── */
function populateResults(data) {
  /* Audio meta */
  document.getElementById('resultFileName').textContent = data.filename;
  document.getElementById('resultDuration').textContent = data.duration + ' s';
  document.getElementById('resultSR').textContent       = data.sample_rate + ' Hz';

  /* Charts */
  document.getElementById('waveformImg').src    = data.waveform_url    + '?t=' + Date.now();
  document.getElementById('spectrogramImg').src = data.spectrogram_url + '?t=' + Date.now();

  /* Feature grid */
  const fg = document.getElementById('featureGrid');
  fg.innerHTML = '';
  const labels = {
    zcr:       'Zero Crossing Rate',
    centroid:  'Spectral Centroid',
    bandwidth: 'Spectral Bandwidth',
    rolloff:   'Spectral Roll-off',
    flatness:  'Spectral Flatness',
    rms:       'RMS Energy',
    tempo:     'Tempo (BPM)',
  };
  Object.entries(data.features).forEach(([k, v]) => {
    const div = document.createElement('div');
    div.className = 'feature-item';
    div.innerHTML = `<div class="feature-key">${labels[k] || k}</div>
                     <div class="feature-val">${v}</div>`;
    fg.appendChild(div);
  });

  /* Prediction */
  const pred = data.prediction;
  const isPathogenic = pred.risk_level > 1;

  const resultCard = document.getElementById('resultCard');
  resultCard.classList.remove('normal', 'warning');
  resultCard.classList.add(isPathogenic ? 'warning' : 'normal');

  document.getElementById('resultIconWrap').textContent = isPathogenic ? '⚠️' : '✅';
  document.getElementById('resultLabel').textContent    = pred.label;
  document.getElementById('resultLabel').style.color   = isPathogenic ? '#ef4444' : '#10b981';
  document.getElementById('resultSublabel').textContent = `Anomaly score: ${pred.score} / 100`;
  document.getElementById('confidenceVal').textContent  = pred.confidence + '%';

  setTimeout(() => {
    document.getElementById('confidenceBar').style.width = pred.confidence + '%';
  }, 200);

  /* Risk rows */
  ['riskLow', 'riskMod', 'riskHigh'].forEach(id => {
    document.getElementById(id).classList.remove('active');
  });
  const riskMap = { 1: 'riskLow', 2: 'riskMod', 3: 'riskHigh' };
  const activeId = riskMap[pred.risk_level];
  if (activeId) document.getElementById(activeId).classList.add('active');

  /* Risk badge */
  const riskBadge = document.getElementById('riskBadge');
  riskBadge.textContent = pred.risk;
  riskBadge.className   = 'risk-badge';
  if (pred.risk_level === 1) riskBadge.classList.add('low');
  else if (pred.risk_level === 2) riskBadge.classList.add('mod');
  else riskBadge.classList.add('high');

  /* Gauge */
  animateGauge(pred.score);
}

/* ── Gauge Animation ─────────────────────────────────────────────── */
function animateGauge(score) {
  const arc       = document.getElementById('gaugeArc');
  const gaugeText = document.getElementById('gaugeText');
  const total     = 251.2;               // circumference of the arc
  const offset    = total - (total * score / 100);

  setTimeout(() => { arc.style.strokeDashoffset = offset; }, 200);

  /* Number count-up */
  let current = 0;
  const end   = Math.round(score);
  const dur   = 1200;
  const step  = dur / end || 1;
  const timer = setInterval(() => {
    current += 1;
    gaugeText.textContent = current;
    if (current >= end) clearInterval(timer);
  }, step);
}

/* ── Helpers ─────────────────────────────────────────────────────── */
function showLoading() {
  loadingOverlay.style.display = 'flex';
  analyzeBtn.disabled = true;
  analyzeBtnText.textContent = 'Analysing…';
}
function hideLoading() {
  loadingOverlay.style.display = 'none';
  analyzeBtn.disabled = false;
  analyzeBtnText.textContent = 'Analyze Audio';
}
function showError(msg) {
  errorMsg.textContent  = msg;
  errorToast.style.display = 'flex';
}
function hideError() {
  errorToast.style.display = 'none';
}
function formatBytes(bytes) {
  if (bytes < 1024)        return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}
