const video = document.getElementById('videoElement');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const predictionText = document.getElementById('prediction-text');
const confidenceBar = document.getElementById('confidence-bar');
const confidenceDisplay = document.getElementById('confidence-text');
const statusText = document.getElementById('status-text');

let stream = null;
let predictionInterval = null;
const BACKEND_URL = 'http://localhost:5000/predict';

startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);

async function startCamera() {
    try {
        statusText.textContent = "Requesting camera access...";
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;

        startBtn.disabled = true;
        stopBtn.disabled = false;

        statusText.textContent = "Camera active. Starting prediction loop...";
        statusText.style.color = "#10b981"; // Success green

        // Start sending frames
        predictionInterval = setInterval(captureAndPredict, 1000); // Every 1 second
    } catch (err) {
        console.error("Error accessing camera:", err);
        statusText.textContent = "Error: Could not access camera.";
        statusText.style.color = "#ef4444"; // Error red
    }
}

function stopCamera() {
    if (stream) {
        const tracks = stream.getTracks();
        tracks.forEach(track => track.stop());
        video.srcObject = null;
        stream = null;
    }

    if (predictionInterval) {
        clearInterval(predictionInterval);
        predictionInterval = null;
    }

    startBtn.disabled = false;
    stopBtn.disabled = true;
    statusText.textContent = "System stopped.";
    statusText.style.color = "#fbbf24"; // Warning yellow
    predictionText.textContent = "Waiting...";
    confidenceBar.style.width = "0%";
    confidenceDisplay.textContent = "0%";
}

async function captureAndPredict() {
    if (!stream) return;

    const canvas = document.createElement('canvas');
    canvas.width = 300; // Resize for speed
    canvas.height = 300;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const imageData = canvas.toDataURL('image/jpeg', 0.8);

    try {
        statusText.textContent = "Sending frame...";
        const response = await fetch(BACKEND_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ image: imageData }),
        });

        if (response.ok) {
            const result = await response.json();
            updateUI(result);
            statusText.textContent = "Connected to AI Model";
        } else {
            console.warn("Backend error:", response.status);
            statusText.textContent = "Backend Connection Error";
            statusText.style.color = "#ef4444";
        }
    } catch (err) {
        console.error("Prediction error:", err);
        statusText.textContent = "Connection failed. Is backend running?";
        statusText.style.color = "#ef4444";
    }
}

function updateUI(result) {
    if (result.label) {
        predictionText.textContent = result.label;
        const confidence = parseFloat(result.confidence);
        confidenceBar.style.width = `${confidence}%`;
        confidenceDisplay.textContent = `${confidence}%`;

        // Dynamic color based on confidence
        if (confidence > 80) {
            predictionText.style.color = "#10b981"; // Green
        } else if (confidence > 50) {
            predictionText.style.color = "#fbbf24"; // Yellow
        } else {
            predictionText.style.color = "#ef4444"; // Red
        }
    }
}
