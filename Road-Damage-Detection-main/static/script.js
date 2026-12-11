// ===================== SHARED STATE =====================
const confSlider = document.getElementById('confSlider');
const confValue = document.getElementById('confValue');
const errorBanner = document.getElementById('errorBanner');
const liveBadge = document.getElementById('liveBadge');
const liveBadgeText = document.getElementById('liveBadgeText');
const emptyState = document.getElementById('emptyState');
const imageResult = document.getElementById('imageResult');
const mainVideo = document.getElementById('mainVideo');
const overlayCanvas = document.getElementById('overlayCanvas');
const captureCanvas = document.getElementById('captureCanvas');
const fpsCounter = document.getElementById('fpsCounter');
const loader = document.getElementById('loader');
const liveBtn = document.getElementById('liveBtn');

let sessionCounts = { D00: 0, D10: 0, D20: 0, D40: 0 }; // unique-defect counts (image: per-image, video/live: deduplicated across frames)
let cameraStream = null;
let detectionInterval = null;
let detectBusy = false;
let frameCount = 0;
let fpsWindowStart = Date.now();
let consecutiveFailures = 0;
const MAX_CONSECUTIVE_FAILURES = 5;

confSlider.oninput = () => { confValue.innerText = confSlider.value + "%"; };
// Slider is labeled "Sensitivity" so higher = detect MORE (including subtle
// damage). That means the actual YOLO confidence threshold sent to the
// server is the INVERSE of the slider value: high sensitivity -> low
// confidence threshold -> more (weaker) detections are allowed through.
function getConfidence() {
    const sensitivity = parseInt(confSlider.value, 10);
    const threshold = Math.max(0.05, (100 - sensitivity) / 100);
    return threshold.toFixed(2);
}

function showError(msg) {
    errorBanner.innerText = "⚠ " + msg;
    errorBanner.style.display = 'block';
    setTimeout(() => { errorBanner.style.display = 'none'; }, 4500);
}

function showToast(msg) {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.innerText = msg;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}

const DAMAGE_LABELS = { D00: 'Longitudinal crack', D10: 'Transverse crack', D20: 'Alligator crack', D40: 'Pothole' };
const DAMAGE_COLORS = { D00: '#FFB61E', D10: '#FF7A00', D20: '#ef4476', D40: '#ef4444', OTHER: '#4ade80' };

function renderCounts() {
    document.getElementById('d00').innerText = sessionCounts.D00;
    document.getElementById('d10').innerText = sessionCounts.D10;
    document.getElementById('d20').innerText = sessionCounts.D20;
    document.getElementById('d40').innerText = sessionCounts.D40;
    document.getElementById('dTotal').innerText =
        sessionCounts.D00 + sessionCounts.D10 + sessionCounts.D20 + sessionCounts.D40;
}

// A static image is a single frame - every detected box IS a distinct
// physical defect already, so counts are used exactly as the model returns them.
function setCountsFromImage(counts) {
    sessionCounts = {
        D00: counts.D00 || 0,
        D10: counts.D10 || 0,
        D20: counts.D20 || 0,
        D40: counts.D40 || 0
    };
    renderCounts();
    for (const key of ['D00', 'D10', 'D20', 'D40']) {
        if (sessionCounts[key] > 0) showToast('🚧 ' + DAMAGE_LABELS[key] + ' detected!');
    }
}

// ===================== UNIQUE-DEFECT TRACKER (video / live camera) =====================
// A single physical crack/pothole gets re-detected on many consecutive video
// frames. Naively summing per-frame counts would massively over-count it
// (e.g. one pothole visible for 3 seconds at 2 ticks/sec = "50 potholes").
// This is a lightweight IoU-based tracker (matches boxes of the same class
// across ticks by overlap) - not a full production tracker like SORT/DeepSORT,
// but enough for a project-level "count unique defects, not raw detections" goal.
let activeTracks = { D00: [], D10: [], D20: [], D40: [] };
let currentTick = 0;
const IOU_MATCH_THRESHOLD = 0.3;
const TRACK_EXPIRY_TICKS = 40; // ~20s of not being re-seen before a track is dropped from matching

function boxIoU(a, b) {
    const x1 = Math.max(a.x1, b.x1);
    const y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2);
    const y2 = Math.min(a.y2, b.y2);
    const interArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
    const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    const unionArea = areaA + areaB - interArea;
    return unionArea > 0 ? interArea / unionArea : 0;
}

function processFrameForUniqueDefects(boxes) {
    currentTick++;
    if (!boxes) { renderCounts(); return; }

    for (const code of ['D00', 'D10', 'D20', 'D40']) {
        const detections = boxes.filter(b => b.code === code);

        detections.forEach(det => {
            let matched = false;
            for (const track of activeTracks[code]) {
                if (boxIoU(det, track) >= IOU_MATCH_THRESHOLD) {
                    // Same physical defect seen again - just update its last-known
                    // position/frame, do NOT count it a second time.
                    track.x1 = det.x1; track.y1 = det.y1; track.x2 = det.x2; track.y2 = det.y2;
                    track.lastSeen = currentTick;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                activeTracks[code].push({ x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2, lastSeen: currentTick });
                sessionCounts[code]++;
                showToast('🚧 ' + DAMAGE_LABELS[code] + ' detected!');
            }
        });

        // Drop tracks not re-seen in a while - keeps matching cheap on long
        // sessions and lets a genuinely new defect at the same rough spot count again.
        activeTracks[code] = activeTracks[code].filter(t => currentTick - t.lastSeen <= TRACK_EXPIRY_TICKS);
    }

    renderCounts();
}

function resetCounts() {
    sessionCounts = { D00: 0, D10: 0, D20: 0, D40: 0 };
    activeTracks = { D00: [], D10: [], D20: [], D40: [] };
    currentTick = 0;
    renderCounts();
    document.getElementById('conditionResult').style.display = 'none';
}

// ===================== AI-BASED ROAD CONDITION SCORE =====================
// Project-defined distress weights (NOT official ASTM PCI weights - this is a
// simplified, project-specific indicator; see disclaimer shown with the result).
const DISTRESS_WEIGHTS = { D00: 1, D10: 1, D20: 2, D40: 3 };

function calculateRoadCondition() {
    const L = sessionCounts.D00 || 0;
    const T = sessionCounts.D10 || 0;
    const A = sessionCounts.D20 || 0;
    const P = sessionCounts.D40 || 0;

    const distressPoints =
        L * DISTRESS_WEIGHTS.D00 +
        T * DISTRESS_WEIGHTS.D10 +
        A * DISTRESS_WEIGHTS.D20 +
        P * DISTRESS_WEIGHTS.D40;

    // Road Condition Score = 100 x exp(-DistressPoints / 30), clamped [0,100]
    let score = 100 * Math.exp(-distressPoints / 30);
    score = Math.max(0, Math.min(100, score));
    score = Math.round(score * 10) / 10; // one decimal place

    let label, color;
    if (score >= 85) { label = 'EXCELLENT'; color = '#4ade80'; }
    else if (score >= 70) { label = 'GOOD'; color = '#a3e635'; }
    else if (score >= 55) { label = 'FAIR'; color = '#FFB61E'; }
    else if (score >= 40) { label = 'POOR'; color = '#FF7A00'; }
    else { label = 'VERY POOR'; color = '#ef4444'; }

    document.getElementById('conditionScoreValue').innerText = score.toFixed(1);
    document.getElementById('conditionScoreValue').style.color = color;
    document.getElementById('conditionLabel').innerText = label;
    document.getElementById('conditionLabel').style.color = color;
    document.getElementById('conditionBarFill').style.width = score + '%';
    document.getElementById('conditionBarFill').style.background = color;
    document.getElementById('distressPointsValue').innerText = distressPoints;
    document.getElementById('breakdownD00').innerText = L;
    document.getElementById('breakdownD10').innerText = T;
    document.getElementById('breakdownD20').innerText = A;
    document.getElementById('breakdownD40').innerText = P;

    document.getElementById('conditionResult').style.display = 'block';
}

document.getElementById('conditionBtn').addEventListener('click', calculateRoadCondition);

function hideAllOutputs() {
    imageResult.style.display = 'none';
    mainVideo.style.display = 'none';
    overlayCanvas.style.display = 'none';
    emptyState.style.display = 'none';
    errorBanner.style.display = 'none';
}

// Maps the video's *displayed* rectangle inside its container, accounting
// for object-fit:contain letterboxing, so boxes line up correctly however
// the video/container aspect ratios differ.
function getVideoDisplayRect(video) {
    const cw = video.clientWidth, ch = video.clientHeight;
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh || !cw || !ch) return { x: 0, y: 0, w: cw, h: ch };

    const containerRatio = cw / ch;
    const videoRatio = vw / vh;
    let dw, dh, dx, dy;
    if (videoRatio > containerRatio) {
        dw = cw; dh = cw / videoRatio; dx = 0; dy = (ch - dh) / 2;
    } else {
        dh = ch; dw = ch * videoRatio; dy = 0; dx = (cw - dw) / 2;
    }
    return { x: dx, y: dy, w: dw, h: dh };
}

function drawBoxes(boxes, frameW, frameH) {
    overlayCanvas.width = mainVideo.clientWidth;
    overlayCanvas.height = mainVideo.clientHeight;
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    if (!boxes || !boxes.length) return;

    const rect = getVideoDisplayRect(mainVideo);
    const scaleX = rect.w / frameW;
    const scaleY = rect.h / frameH;

    boxes.forEach(b => {
        const x = rect.x + b.x1 * scaleX;
        const y = rect.y + b.y1 * scaleY;
        const w = (b.x2 - b.x1) * scaleX;
        const h = (b.y2 - b.y1) * scaleY;
        const color = DAMAGE_COLORS[b.code] || DAMAGE_COLORS.OTHER;

        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        const label = b.label + ' ' + Math.round(b.conf * 100) + '%';
        ctx.font = '600 12px Poppins, sans-serif';
        const tw = ctx.measureText(label).width + 8;
        ctx.fillStyle = color;
        ctx.fillRect(x, Math.max(0, y - 18), tw, 18);
        ctx.fillStyle = '#0d1117';
        ctx.fillText(label, x + 4, Math.max(12, y - 5));
    });
}

// ===================== DETECTION LOOP (shared: camera + uploaded video) =====================
function startDetectionLoop(badgeLabel) {
    stopDetectionLoop();
    consecutiveFailures = 0;
    liveBadge.style.display = 'flex';
    liveBadgeText.innerText = badgeLabel;
    fpsCounter.style.display = 'block';
    frameCount = 0;
    fpsWindowStart = Date.now();
    // Sends a frame roughly every 500ms. If your machine's YOLO inference is
    // slower than this on CPU, requests will simply skip (detectBusy guard)
    // rather than pile up - increase this number further if it still lags.
    detectionInterval = setInterval(runDetectionTick, 500);
}

function stopDetectionLoop() {
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    liveBadge.style.display = 'none';
    fpsCounter.style.display = 'none';
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function runDetectionTick() {
    if (detectBusy || !mainVideo.videoWidth) return;

    // Downscale before sending — full webcam/video resolution (often 1920x1080+)
    // makes CPU-side YOLO inference much slower than it needs to be. 960px on
    // the long edge is still plenty of detail to catch small cracks.
    const MAX_DIM = 960;
    let targetW = mainVideo.videoWidth;
    let targetH = mainVideo.videoHeight;
    if (Math.max(targetW, targetH) > MAX_DIM) {
        const scale = MAX_DIM / Math.max(targetW, targetH);
        targetW = Math.round(targetW * scale);
        targetH = Math.round(targetH * scale);
    }

    captureCanvas.width = targetW;
    captureCanvas.height = targetH;
    captureCanvas.getContext('2d').drawImage(mainVideo, 0, 0, targetW, targetH);

    captureCanvas.toBlob(async (blob) => {
        if (!blob) return;
        detectBusy = true;

        const formData = new FormData();
        formData.append('frame', blob, 'frame.jpg');
        formData.append('confidence', getConfidence());

        // Give the server generous time to finish inference on slower CPUs
        // before giving up — a real "Failed to fetch" happens immediately,
        // this is only a safety net against a request hanging forever.
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 20000);

        try {
            const response = await fetch('/predict_frame', { method: 'POST', body: formData, signal: controller.signal });
            clearTimeout(timeoutId);
            const data = await response.json();

            if (data.error) {
                showError(data.error);
            } else {
                drawBoxes(data.boxes, data.width, data.height);
                processFrameForUniqueDefects(data.boxes);
                consecutiveFailures = 0;

                frameCount++;
                const elapsed = (Date.now() - fpsWindowStart) / 1000;
                if (elapsed >= 1) {
                    fpsCounter.innerText = (frameCount / elapsed).toFixed(1) + ' FPS';
                    frameCount = 0;
                    fpsWindowStart = Date.now();
                }
            }
        } catch (err) {
            clearTimeout(timeoutId);
            consecutiveFailures++;
            console.warn('Frame detection error:', err.name, err.message);

            if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
                stopDetectionLoop();
                const reason = err.name === 'AbortError'
                    ? 'the model is taking too long to respond (machine may be too slow for real-time video)'
                    : 'the connection to the server dropped';
                showError('Detection stopped: ' + reason + '. Restart app.py and try again — check its terminal for the actual Python error.');
                consecutiveFailures = 0;
            }
        } finally {
            detectBusy = false;
        }
    }, 'image/jpeg', 0.8);
}

// ===================== IMAGE UPLOAD =====================
document.getElementById('imageInput').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    stopLiveCamera();
    stopDetectionLoop();
    resetCounts();
    hideAllOutputs();
    loader.innerHTML = '<span class="spinner"></span> Processing image...';
    loader.style.display = 'flex';

    const formData = new FormData();
    formData.append('file', file);
    formData.append('confidence', getConfidence());

    try {
        const response = await fetch('/predict_image', { method: 'POST', body: formData });
        const data = await response.json();
        loader.style.display = 'none';

        if (data.error) {
            showError(data.error);
            emptyState.style.display = 'flex';
            return;
        }

        imageResult.src = data.result_image + "?t=" + new Date().getTime();
        imageResult.style.display = 'block';
        setCountsFromImage(data.counts);
    } catch (err) {
        loader.style.display = 'none';
        showError('Request failed: ' + err.message);
        emptyState.style.display = 'flex';
    }
};

// ===================== VIDEO UPLOAD (real-time overlay while it plays) =====================
document.getElementById('videoInput').onchange = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    stopLiveCamera();
    stopDetectionLoop();
    resetCounts();
    hideAllOutputs();

    loader.innerHTML = '<span class="spinner"></span> Loading video...';
    loader.style.display = 'flex';

    mainVideo.srcObject = null;
    mainVideo.muted = false;
    mainVideo.controls = true;
    mainVideo.src = URL.createObjectURL(file);
    mainVideo.style.display = 'block';
    overlayCanvas.style.display = 'block';

    mainVideo.onloadedmetadata = () => {
        loader.style.display = 'none';
        overlayCanvas.width = mainVideo.clientWidth;
        overlayCanvas.height = mainVideo.clientHeight;
        mainVideo.play().catch(() => {});
    };

    mainVideo.onplay = () => startDetectionLoop('DETECTING');
    mainVideo.onpause = () => stopDetectionLoop();
    mainVideo.onended = () => stopDetectionLoop();
    mainVideo.onerror = () => {
        loader.style.display = 'none';
        showError('Could not load this video file. Try an MP4 (H.264) file.');
        emptyState.style.display = 'flex';
    };
};

// ===================== LIVE CAMERA =====================
async function startLiveCamera() {
    errorBanner.style.display = 'none';

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError('Camera API not available. Use Chrome/Edge and open this over http://127.0.0.1 or https.');
        return;
    }

    // Try the back camera first (phones), but never hard-fail if there isn't one
    // (laptops/desktops only have a front camera) - fall back to any camera.
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } } });
    } catch (err) {
        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
        } catch (err2) {
            showError('Camera access failed: ' + err2.message);
            return;
        }
    }

    stopDetectionLoop();
    resetCounts();
    hideAllOutputs();

    mainVideo.src = "";
    mainVideo.srcObject = cameraStream;
    mainVideo.muted = true;
    mainVideo.controls = false;
    mainVideo.style.display = 'block';
    overlayCanvas.style.display = 'block';

    mainVideo.onloadedmetadata = () => {
        overlayCanvas.width = mainVideo.clientWidth;
        overlayCanvas.height = mainVideo.clientHeight;
        mainVideo.play().catch(() => {});
        startDetectionLoop('LIVE');
    };

    liveBtn.innerText = '⏹ Stop Live Camera';
    liveBtn.classList.add('active');
}

function stopLiveCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
        mainVideo.srcObject = null;
        stopDetectionLoop();
        mainVideo.style.display = 'none';
        overlayCanvas.style.display = 'none';
        if (imageResult.style.display !== 'block') {
            emptyState.style.display = 'flex';
        }
    }
    liveBtn.innerText = '🎥  Start Live Camera';
    liveBtn.classList.remove('active');
}

liveBtn.addEventListener('click', () => {
    if (cameraStream) {
        stopLiveCamera();
    } else {
        startLiveCamera();
    }
});

// ===================== FULLSCREEN =====================
const fullscreenBtn = document.getElementById('fullscreenBtn');

function updateFullscreenBtn() {
    fullscreenBtn.innerText = document.fullscreenElement ? '⤢' : '⛶';
    fullscreenBtn.title = document.fullscreenElement ? 'Exit Fullscreen' : 'Toggle Fullscreen';
}

fullscreenBtn.addEventListener('click', () => {
    if (!document.fullscreenElement) {
        // Fullscreen the whole page - the existing flex/vh-based layout
        // automatically fills the extra space (bigger video, roomier controls).
        document.documentElement.requestFullscreen().catch(err => {
            showError('Fullscreen not available: ' + err.message);
        });
    } else {
        document.exitFullscreen();
    }
});

document.addEventListener('fullscreenchange', updateFullscreenBtn);
