/**
 * Main application logic — wires together webcam, landmark extraction,
 * classifier, and UI interactions.
 */
(function () {
    // DOM elements
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('overlay');
    const ctx = canvas.getContext('2d');
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    const predictionLetter = document.getElementById('predictionLetter');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceText = document.getElementById('confidenceText');
    const textOutput = document.getElementById('textOutput');
    const stagingLetter = document.getElementById('stagingLetter');
    const stagingTimerFill = document.getElementById('stagingTimerFill');
    const btnClear = document.getElementById('btnClear');
    const btnStart = document.getElementById('btnStart');
    const cameraPlaceholder = document.getElementById('cameraPlaceholder');
    const videoWrapper = document.getElementById('videoWrapper');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const toast = document.getElementById('toast');

    // State
    let currentText = '';
    let isRunning = false;
    let stableLetter = null;
    let stableStartTime = 0;
    const STABLE_DURATION = 1200; // ms before auto-appending a letter
    let lastAppended = null;
    let lastAppendTime = 0;
    const REPEAT_COOLDOWN = 800; // ms cooldown before same letter can be appended again

    // Pipeline components
    const extractor = new LandmarkExtractor();
    const classifier = new SignClassifier();

    // ===== Initialization =====

    async function init() {
        showLoading('Loading model...');

        try {
            // Load classifier first (doesn't need camera)
            await classifier.load();
            hideLoading();
            showToast('Model loaded successfully');
        } catch (err) {
            hideLoading();
            showToast('Failed to load model: ' + err.message);
            console.error(err);
        }
    }

    // ===== Camera Start =====

    async function startCamera() {
        if (isRunning) return;

        btnStart.style.display = 'none';
        showLoading('Starting camera...');

        try {
            await extractor.initialize();

            // Set canvas size to match video
            canvas.width = 640;
            canvas.height = 480;

            await extractor.startCamera(video, onFrame);

            isRunning = true;
            cameraPlaceholder.style.display = 'none';
            videoWrapper.querySelector('video').style.display = 'block';
            canvas.style.display = 'block';
            hideLoading();
            updateStatus(true);
            showToast('Camera started — show a sign!');

        } catch (err) {
            hideLoading();
            btnStart.style.display = 'inline-flex';
            showToast('Camera error: ' + err.message);
            console.error(err);
        }
    }

    // ===== Frame Processing =====

    function onFrame(result) {
        // Draw landmarks on canvas
        if (result.hasHand) {
            extractor.drawLandmarks(ctx, result.landmarks, canvas.width, canvas.height);
            updateStatus(true);

            // Classify
            const prediction = classifier.predict(result.normalizedLandmarks);

            // Update UI
            predictionLetter.textContent = prediction.letter;
            confidenceFill.style.width = (prediction.confidence * 100) + '%';
            confidenceText.textContent = (prediction.confidence * 100).toFixed(1) + '%';

            // Auto-append logic
            handleAutoAppend(prediction.letter, prediction.confidence);

        } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            updateStatus(false);
            predictionLetter.textContent = '—';
            confidenceFill.style.width = '0%';
            confidenceText.textContent = '0%';

            // Reset stable tracking when hand is lost
            stableLetter = null;
            stableStartTime = 0;
            updateStaging('', 0);
        }
    }

    // ===== Auto-Append Logic =====

    function handleAutoAppend(letter, confidence) {
        const now = Date.now();

        // Only consider letters with good confidence
        if (confidence < classifier.confidenceThreshold) {
            stableLetter = null;
            stableStartTime = 0;
            updateStaging('', 0);
            return;
        }

        // Check if letter is stable (same as before)
        if (letter === stableLetter) {
            const elapsed = now - stableStartTime;
            const progress = Math.min(elapsed / STABLE_DURATION, 1);
            updateStaging(letter, progress);

            // Append when stable long enough
            if (elapsed >= STABLE_DURATION) {
                // Cooldown: don't re-append same letter too fast
                if (letter !== lastAppended || (now - lastAppendTime) > REPEAT_COOLDOWN) {
                    appendLetter(letter);
                    lastAppended = letter;
                    lastAppendTime = now;
                }
                // Reset for next detection
                stableLetter = null;
                stableStartTime = 0;
                classifier.resetHistory();
                updateStaging('', 0);
            }
        } else {
            // New letter detected — start tracking
            stableLetter = letter;
            stableStartTime = now;
            updateStaging(letter, 0);
        }
    }

    // ===== Text Management =====

    function appendLetter(letter) {
        currentText += letter;
        renderText();
    }

    function backspace() {
        if (currentText.length > 0) {
            currentText = currentText.slice(0, -1);
            renderText();
        }
    }

    function addSpace() {
        currentText += ' ';
        renderText();
    }

    function clearText() {
        currentText = '';
        renderText();
    }

    function renderText() {
        if (currentText.length === 0) {
            textOutput.innerHTML = '<span class="placeholder">Recognized text will appear here...</span><span class="cursor"></span>';
        } else {
            // Escape HTML and show text with cursor
            const escaped = currentText
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/ /g, '&nbsp;');
            textOutput.innerHTML = escaped + '<span class="cursor"></span>';
        }
        // Auto-scroll to bottom
        textOutput.scrollTop = textOutput.scrollHeight;
    }

    // ===== UI Updates =====

    function updateStatus(active) {
        statusDot.className = 'status-dot' + (active ? ' active' : '');
        statusText.textContent = active ? 'Hand detected' : 'No hand';
    }

    function updateStaging(letter, progress) {
        stagingLetter.textContent = letter || '—';
        stagingTimerFill.style.width = (progress * 100) + '%';
    }

    function showLoading(msg) {
        if (loadingOverlay) {
            loadingOverlay.style.display = 'flex';
            loadingOverlay.querySelector('.loading-text').textContent = msg;
        }
    }

    function hideLoading() {
        if (loadingOverlay) {
            loadingOverlay.style.display = 'none';
        }
    }

    function showToast(msg) {
        toast.textContent = msg;
        toast.classList.add('show');
        setTimeout(() => toast.classList.remove('show'), 3000);
    }

    // ===== Keyboard Controls =====

    document.addEventListener('keydown', (e) => {
        // Don't intercept if user is in an input field
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

        switch (e.key) {
            case 'Backspace':
                e.preventDefault();
                backspace();
                break;
            case ' ':
                e.preventDefault();
                addSpace();
                break;
            case 'Escape':
                clearText();
                break;
        }
    });

    // ===== Button Handlers =====

    if (btnStart) {
        btnStart.addEventListener('click', startCamera);
    }

    if (btnClear) {
        btnClear.addEventListener('click', clearText);
    }

    // ===== Initialize on page load =====

    if (document.getElementById('appPage')) {
        init();
        renderText();
    }
})();
