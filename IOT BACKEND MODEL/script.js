// ─── Configuration ─────────────────────────────────────────────────────────
const API_URL = '/api';
const FRAME_INTERVAL = 200;
const ALERT_DURATION = 3000;
const DROWSY_COUNTER_THRESHOLD = 3;

// ─── DOM Elements ──────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const video            = $('videoElement');
const videoPlaceholder = $('videoPlaceholder');
const videoHud         = $('videoHud');
const drowsyOverlay    = $('drowsyOverlay');
const startBtn         = $('startBtn');
const calibrateBtn     = $('calibrateBtn');
const stopBtn          = $('stopBtn');
const faceStatus       = $('faceStatus');
const eyeStatus        = $('eyeStatus');
const yawnStatus       = $('yawnStatus');
const earValue         = $('earValue');
const faceDot          = $('faceDot');
const eyesDot          = $('eyesDot');
const mouthDot         = $('mouthDot');
const statusBadge      = $('statusBadge');
const statusBadgeText  = $('statusBadgeText');
const earBadge         = $('earBadge');
const earHudValue      = $('earHudValue');
const recDot           = $('recDot');
const recText          = $('recText');
const thresholdSlider  = $('thresholdSlider');
const thresholdDisplay = $('thresholdDisplay');
const sensitivitySlider  = $('sensitivitySlider');
const sensitivityDisplay = $('sensitivityDisplay');
const soundToggle      = $('soundToggle');
const nightModeToggle  = $('nightModeToggle');
const alertCountEl     = $('alertCount');
const monitorTimeEl    = $('monitorTime');
const avgEAREl         = $('avgEAR');
const faceConfidenceEl = $('faceConfidence');
const connectionBadge  = $('connectionBadge');
const connectionText   = $('connectionText');
const clockDisplay     = $('clockDisplay');
const calibrationBar   = $('calibrationBar');
const calProgress      = $('calProgress');
const calTime          = $('calTime');
const gaugeFill        = $('gaugeFill');
const gaugeValue       = $('gaugeValue');

// ─── State ─────────────────────────────────────────────────────────────────
let stream = null;
let processingInterval = null;
let drowsyCounter = 0;
let alertActive = false;
let alertTimeout = null;
let monitorTimeInterval = null;
let clockInterval = null;

let stats = {
    alertCount: 0,
    monitorStartTime: null,
    earValues: [],
    faceDetectedCount: 0,
    totalFrames: 0
};

// ─── Init ──────────────────────────────────────────────────────────────────
window.addEventListener('load', () => {
    startBtn.addEventListener('click', startDetection);
    calibrateBtn.addEventListener('click', calibrateEyes);
    stopBtn.addEventListener('click', stopDetection);
    thresholdSlider.addEventListener('input', updateThreshold);
    sensitivitySlider.addEventListener('input', updateSensitivity);
    soundToggle.addEventListener('change', () => localStorage.setItem('sound', soundToggle.checked));
    nightModeToggle.addEventListener('change', () => localStorage.setItem('nightMode', nightModeToggle.checked));

    updateThreshold();
    updateSensitivity();
    loadPreferences();
    checkBackendStatus();
    startClock();
});

// ─── Clock ─────────────────────────────────────────────────────────────────
function startClock() {
    function tick() {
        const now = new Date();
        clockDisplay.textContent = now.toLocaleTimeString('en-US', {
            hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
        });
    }
    tick();
    clockInterval = setInterval(tick, 1000);
}

// ─── Toast Notification ────────────────────────────────────────────────────
let toastTimer = null;
function showToast(message, type = 'info') {
    const toast = $('toast');
    const icon = $('toastIcon');
    const msg = $('toastMessage');

    const icons = {
        success: 'fa-check-circle',
        error: 'fa-times-circle',
        warning: 'fa-exclamation-triangle',
        info: 'fa-info-circle'
    };

    toast.className = 'toast ' + type;
    icon.className = 'fas ' + (icons[type] || icons.info);
    msg.textContent = message;
    toast.classList.add('show');

    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('show'), 4000);
}

// ─── Backend Check ─────────────────────────────────────────────────────────
async function checkBackendStatus() {
    try {
        const res = await fetch(`${API_URL}/status`);
        const data = await res.json();
        if (data.status === 'API is running') {
            setConnectionStatus(true);
            if (!data.model_loaded) {
                showToast('Warning: ML model not loaded on server', 'warning');
                startBtn.disabled = true;
            }
        }
    } catch (err) {
        console.error('Backend check failed:', err);
        setConnectionStatus(false);
        showToast('Cannot connect to backend. Make sure the server is running.', 'error');
        startBtn.disabled = true;
    }
}

function setConnectionStatus(connected) {
    connectionBadge.className = 'connection-badge ' + (connected ? 'connected' : 'disconnected');
    connectionText.textContent = connected ? 'Connected' : 'Disconnected';
    if (connected) {
        startBtn.disabled = false;
    }
}

// ─── Start Detection (with Auto-Calibration) ──────────────────────────────
async function startDetection() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
            audio: false
        });
        video.srcObject = stream;
        videoPlaceholder.classList.add('hidden');
        videoHud.style.display = 'flex';

        startBtn.disabled = true;
        calibrateBtn.disabled = true;
        stopBtn.disabled = false;

        // Update recording indicator
        recDot.classList.remove('inactive');
        recText.textContent = 'CALIBRATING';
        recText.style.color = 'var(--accent-amber)';

        // Set status badge to calibrating
        setStatusBadge('idle', 'CALIBRATING');

        showToast('Keep your eyes OPEN normally — auto-calibrating your EAR...', 'info');

        // ── Auto-Calibration Phase (5 seconds) ──────────────────────
        const calibrated = await runAutoCalibration();

        if (!calibrated) {
            showToast('Calibration failed. Using default threshold (0.25). Monitoring started.', 'warning');
        }

        // ── Begin Monitoring ────────────────────────────────────────
        recText.textContent = 'LIVE';
        recText.style.color = 'var(--accent-red)';
        setStatusBadge('safe', 'MONITORING');
        calibrateBtn.disabled = false;

        // Start processing frames
        processingInterval = setInterval(processFrame, FRAME_INTERVAL);

        // Start session timer
        stats.monitorStartTime = Date.now();
        monitorTimeInterval = setInterval(updateMonitorTime, 1000);

        showToast('Monitoring active! Personalized threshold set.', 'success');
    } catch (err) {
        console.error('Camera error:', err);
        showToast('Cannot access camera. Please grant permission and try again.', 'error');
        startBtn.disabled = false;
    }
}

// ─── Auto-Calibration ──────────────────────────────────────────────────────
function runAutoCalibration() {
    return new Promise((resolve) => {
        const duration = 5000; // 5 seconds
        const interval = 200;  // capture every 200ms
        const startTime = Date.now();
        let frames = [];

        // Show calibration bar
        calibrationBar.classList.add('visible');

        const calInterval = setInterval(async () => {
            const elapsed = Date.now() - startTime;
            const remaining = Math.ceil((duration - elapsed) / 1000);
            const pct = Math.min((elapsed / duration) * 100, 100);

            calProgress.style.width = pct + '%';
            calTime.textContent = remaining + 's';

            if (elapsed >= duration) {
                clearInterval(calInterval);
                calibrationBar.classList.remove('visible');
                calProgress.style.width = '0%';

                // Send frames to backend for threshold computation
                try {
                    const res = await fetch(`${API_URL}/calibrate`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ frames })
                    });
                    const data = await res.json();

                    if (data.threshold) {
                        thresholdSlider.value = data.threshold;
                        thresholdDisplay.textContent = data.threshold.toFixed(3);
                        localStorage.setItem('threshold', data.threshold);
                        showToast(`Your EAR threshold: ${data.threshold.toFixed(3)} (avg EAR: ${data.avg_ear ? data.avg_ear.toFixed(3) : '—'})`, 'success');
                        resolve(true);
                    } else {
                        resolve(false);
                    }
                } catch (err) {
                    console.error('Calibration error:', err);
                    resolve(false);
                }
            } else {
                // Capture frame
                if (video.videoWidth > 0) {
                    const canvas = document.createElement('canvas');
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                    canvas.getContext('2d').drawImage(video, 0, 0);
                    frames.push(canvas.toDataURL('image/jpeg', 0.8));
                }
            }
        }, interval);
    });
}

// ─── Stop Detection ────────────────────────────────────────────────────────
function stopDetection() {
    clearInterval(processingInterval);
    clearInterval(monitorTimeInterval);
    processingInterval = null;

    if (stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
    }
    video.srcObject = null;
    videoPlaceholder.classList.remove('hidden');
    videoHud.style.display = 'none';

    startBtn.disabled = false;
    calibrateBtn.disabled = false;
    stopBtn.disabled = true;

    recDot.classList.add('inactive');
    recText.textContent = 'IDLE';
    recText.style.color = 'var(--text-muted)';

    drowsyOverlay.classList.remove('active');
    alertActive = false;
    drowsyCounter = 0;

    resetStatusUI();
    computeFinalStats();

    showToast('Monitoring stopped.', 'info');
}

// ─── Manual Re-Calibration (pauses detection, recalibrates, resumes) ───────
async function calibrateEyes() {
    try {
        // If not streaming, open camera first
        if (!stream) {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            video.srcObject = stream;
            videoPlaceholder.classList.add('hidden');
        }

        // Pause detection if running
        const wasMonitoring = !!processingInterval;
        if (wasMonitoring) {
            clearInterval(processingInterval);
            processingInterval = null;
        }

        calibrateBtn.disabled = true;
        startBtn.disabled = true;

        setStatusBadge('idle', 'RE-CALIBRATING');
        recText.textContent = 'CALIBRATING';
        recText.style.color = 'var(--accent-amber)';
        showToast('Re-calibrating — keep your eyes OPEN normally for 5 seconds', 'info');

        const calibrated = await runAutoCalibration();

        if (calibrated) {
            showToast('Re-calibration successful! New threshold applied.', 'success');
        } else {
            showToast('Re-calibration failed. Previous threshold kept.', 'warning');
        }

        calibrateBtn.disabled = false;

        // Resume detection if it was running
        if (wasMonitoring) {
            processingInterval = setInterval(processFrame, FRAME_INTERVAL);
            setStatusBadge('safe', 'MONITORING');
            recText.textContent = 'LIVE';
            recText.style.color = 'var(--accent-red)';
        } else {
            // Close camera if we opened it just for calibration
            startBtn.disabled = false;
            if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
            video.srcObject = null;
            videoPlaceholder.classList.remove('hidden');
            recText.textContent = 'IDLE';
            recText.style.color = 'var(--text-muted)';
        }
    } catch (err) {
        showToast('Camera access failed for calibration.', 'error');
        calibrateBtn.disabled = false;
        startBtn.disabled = false;
    }
}

// ─── Frame Processing ──────────────────────────────────────────────────────
async function processFrame() {
    if (!video.videoWidth) return;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    const imageData = canvas.toDataURL('image/jpeg', 0.8);

    try {
        const res = await fetch(`${API_URL}/detect`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image: imageData,
                eye_threshold: parseFloat(thresholdSlider.value),
                night_mode: nightModeToggle.checked,
                sensitivity: parseInt(sensitivitySlider.value)
            })
        });

        const data = await res.json();
        if (data.error) {
            console.error('Detection error:', data.error);
            return;
        }

        updateDetectionUI(data);

        // Stats
        stats.totalFrames++;
        if (data.face_detected) stats.faceDetectedCount++;
        if (data.eye_aspect_ratio !== undefined) {
            stats.earValues.push(data.eye_aspect_ratio);
            const recent = stats.earValues.slice(-20);
            avgEAREl.textContent = (recent.reduce((a, b) => a + b, 0) / recent.length).toFixed(2);
        }

        // Face confidence display
        if (stats.totalFrames > 0) {
            const pct = Math.round((stats.faceDetectedCount / stats.totalFrames) * 100);
            faceConfidenceEl.textContent = pct + '%';
        }

        // Drowsy handling
        if (data.drowsy) {
            drowsyCounter++;
            if (drowsyCounter >= DROWSY_COUNTER_THRESHOLD && !alertActive) {
                triggerAlert();
            }
        } else {
            drowsyCounter = Math.max(0, drowsyCounter - 1);
        }
    } catch (err) {
        console.error('Frame processing error:', err);
        setConnectionStatus(false);
        showToast('Lost connection to backend.', 'error');
        stopDetection();
    }
}

// ─── Update UI ─────────────────────────────────────────────────────────────
function updateDetectionUI(data) {
    // Face
    if (data.face_detected) {
        faceStatus.textContent = 'Detected';
        faceDot.className = 'status-dot ok';
    } else {
        faceStatus.textContent = 'Not found';
        faceDot.className = 'status-dot warn';
        eyeStatus.textContent = '—';
        yawnStatus.textContent = '—';
        earValue.textContent = '—';
        eyesDot.className = 'status-dot off';
        mouthDot.className = 'status-dot off';
        setStatusBadge('idle', 'NO FACE');
        updateGauge(0);
        earHudValue.textContent = '---';
        return;
    }

    // Eyes
    if (data.eyes_closed) {
        eyeStatus.textContent = 'Closed';
        eyesDot.className = 'status-dot warn';
    } else {
        eyeStatus.textContent = 'Open';
        eyesDot.className = 'status-dot ok';
    }

    // Yawn
    if (data.yawning) {
        yawnStatus.textContent = 'Yawning';
        mouthDot.className = 'status-dot warn';
    } else {
        yawnStatus.textContent = 'Normal';
        mouthDot.className = 'status-dot ok';
    }

    // EAR value
    if (data.eye_aspect_ratio !== undefined) {
        const ear = data.eye_aspect_ratio.toFixed(3);
        earValue.textContent = ear;
        earHudValue.textContent = ear;
        updateGauge(data.eye_aspect_ratio);
    }

    // Status badge
    if (data.drowsy || data.eyes_closed || data.yawning) {
        if (data.drowsy) {
            setStatusBadge('danger', 'DROWSY');
        } else if (data.eyes_closed) {
            setStatusBadge('danger', 'EYES CLOSED');
        } else {
            setStatusBadge('danger', 'YAWNING');
        }
    } else {
        setStatusBadge('safe', 'ALERT');
    }
}

function setStatusBadge(type, text) {
    statusBadge.className = 'hud-badge ' + type;
    statusBadgeText.textContent = text;
}

function updateGauge(ear) {
    // Gauge arc length = 188.5 (half circle with r=60 approx)
    const maxEar = 0.5;
    const ratio = Math.min(ear / maxEar, 1);
    const dashoffset = 188.5 * (1 - ratio);
    gaugeFill.style.strokeDashoffset = dashoffset;
    gaugeValue.textContent = ear.toFixed(2);

    const threshold = parseFloat(thresholdSlider.value);
    if (ear < threshold && ear > 0) {
        gaugeFill.classList.add('warn');
    } else {
        gaugeFill.classList.remove('warn');
    }
}

function resetStatusUI() {
    faceStatus.textContent = '—';
    eyeStatus.textContent = '—';
    yawnStatus.textContent = '—';
    earValue.textContent = '—';
    faceDot.className = 'status-dot off';
    eyesDot.className = 'status-dot off';
    mouthDot.className = 'status-dot off';
    earHudValue.textContent = '---';
    updateGauge(0);
}

// ─── Alert ─────────────────────────────────────────────────────────────────
function triggerAlert() {
    if (soundToggle.checked) {
        try {
            const audio = new Audio('data:audio/wav;base64,UklGRnQHAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YU8HAACAgICAgICAgICAgICAgICAgICAgICAgIA9PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICAPT09PT09PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgIA9PT09PT09PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgID09PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICAgPT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgICAgIA9PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICAgICA9PT09PYCAgICAgICAgICAgICAgICAgICAgICAgPT09PT2AgICAgICAgICAgICAgICAgICAgICAgID09PT09gICAgICAgICAgICAgICAgICAgICAgICA9PT09PYCAgICAgICAgICAgICAgICAgICAgICAgPT09PT2AgICAgICAgICAgICAgICAgICAgICAgID09PT09PT09PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICAPT09PT09PT09PT09PT09PT09PT09PT09PT09PYCAgICAgICAgICAgICAgICAgICAgIA9PT09PT09PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAgD09PT09PT09PT09PT09PT09PT09PT09PT09PT2AgICAgICAgICAgICAgICAgICAgICA9PT09PT09PT09PT09PT09PT09PT09PT09PT09gICAgICAgICAgICAgICAgICAgICAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAgICAgICAgICAgICAgICAgICAgICAgIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA');
            audio.play().catch(() => {});
        } catch (e) {}
    }

    drowsyOverlay.classList.add('active');
    alertActive = true;

    stats.alertCount++;
    alertCountEl.textContent = stats.alertCount;

    clearTimeout(alertTimeout);
    alertTimeout = setTimeout(() => {
        drowsyOverlay.classList.remove('active');
        alertActive = false;
    }, ALERT_DURATION);
}

// ─── Controls ──────────────────────────────────────────────────────────────
function updateThreshold() {
    thresholdDisplay.textContent = parseFloat(thresholdSlider.value).toFixed(3);
    localStorage.setItem('threshold', thresholdSlider.value);
}

function updateSensitivity() {
    const labels = { 1: 'Very Low', 2: 'Low', 3: 'Medium', 4: 'High', 5: 'Very High' };
    sensitivityDisplay.textContent = labels[sensitivitySlider.value] || 'Medium';
    localStorage.setItem('sensitivity', sensitivitySlider.value);
}

// ─── Timer ─────────────────────────────────────────────────────────────────
function updateMonitorTime() {
    if (!stats.monitorStartTime) return;
    const elapsed = Math.floor((Date.now() - stats.monitorStartTime) / 1000);
    const m = Math.floor(elapsed / 60).toString().padStart(2, '0');
    const s = (elapsed % 60).toString().padStart(2, '0');
    monitorTimeEl.textContent = `${m}:${s}`;
}

function computeFinalStats() {
    if (stats.earValues.length > 0) {
        avgEAREl.textContent = (stats.earValues.reduce((a, b) => a + b, 0) / stats.earValues.length).toFixed(2);
    }
    if (stats.totalFrames > 0) {
        faceConfidenceEl.textContent = Math.round((stats.faceDetectedCount / stats.totalFrames) * 100) + '%';
    }
}

// ─── Preferences ───────────────────────────────────────────────────────────
function loadPreferences() {
    const threshold = localStorage.getItem('threshold');
    if (threshold) { thresholdSlider.value = threshold; updateThreshold(); }

    const sensitivity = localStorage.getItem('sensitivity');
    if (sensitivity) { sensitivitySlider.value = sensitivity; updateSensitivity(); }

    const sound = localStorage.getItem('sound');
    if (sound !== null) soundToggle.checked = sound === 'true';

    const night = localStorage.getItem('nightMode');
    if (night !== null) nightModeToggle.checked = night === 'true';
}