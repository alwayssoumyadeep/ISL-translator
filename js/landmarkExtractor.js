/**
 * LandmarkExtractor — MediaPipe Hands wrapper for browser-based hand landmark detection.
 *
 * Pipeline: Video Frame → MediaPipe Hands → 21 normalized landmarks (x, y, z)
 */
class LandmarkExtractor {
    constructor() {
        this.hands = null;
        this.camera = null;
        this.isReady = false;
        this.onResults = null;
    }

    /**
     * Initialize MediaPipe Hands.
     * Must be called before processing frames.
     */
    async initialize() {
        // Load MediaPipe scripts from CDN
        await this._loadScript('https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js');
        await this._loadScript('https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js');
        await this._loadScript('https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js');

        this.hands = new Hands({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        this.hands.setOptions({
            maxNumHands: 1,
            modelComplexity: 0,  // 0 = lite (fastest), 1 = full
            minDetectionConfidence: 0.6,
            minTrackingConfidence: 0.5
        });

        this.hands.onResults((results) => {
            if (this.onResults) {
                this.onResults(results);
            }
        });

        this.isReady = true;
    }

    /**
     * Start camera and begin processing frames.
     * @param {HTMLVideoElement} videoElement - The video element to use
     * @param {Function} onFrame - Called each frame with { landmarks, multiHandLandmarks }
     */
    async startCamera(videoElement, onFrame) {
        if (!this.isReady) {
            throw new Error('LandmarkExtractor not initialized. Call initialize() first.');
        }

        this.onResults = (results) => {
            const processed = {
                hasHand: false,
                landmarks: null,
                normalizedLandmarks: null,
                multiHandLandmarks: results.multiHandLandmarks
            };

            if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
                const hand = results.multiHandLandmarks[0];
                processed.hasHand = true;
                processed.landmarks = hand;
                processed.normalizedLandmarks = this.normalizeLandmarks(hand);
            }

            if (onFrame) onFrame(processed);
        };

        this.camera = new Camera(videoElement, {
            onFrame: async () => {
                await this.hands.send({ image: videoElement });
            },
            width: 640,
            height: 480
        });

        await this.camera.start();
    }

    /**
     * Stop the camera.
     */
    stopCamera() {
        if (this.camera) {
            this.camera.stop();
            this.camera = null;
        }
    }

    /**
     * Normalize landmarks: translate to wrist origin, scale-invariant.
     * @param {Array} landmarks - 21 MediaPipe hand landmarks
     * @returns {Float32Array} - 63-dim normalized vector
     */
    normalizeLandmarks(landmarks) {
        const points = landmarks.map(lm => [lm.x, lm.y, lm.z]);

        // Subtract wrist (landmark 0)
        const wrist = points[0];
        const centered = points.map(p => [
            p[0] - wrist[0],
            p[1] - wrist[1],
            p[2] - wrist[2]
        ]);

        // Scale normalization
        const distances = centered.map(p =>
            Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        );
        const maxDist = Math.max(...distances);

        const normalized = maxDist > 0
            ? centered.map(p => [p[0] / maxDist, p[1] / maxDist, p[2] / maxDist])
            : centered;

        // Flatten to 63-dim vector
        const flat = new Float32Array(63);
        for (let i = 0; i < 21; i++) {
            flat[i * 3] = normalized[i][0];
            flat[i * 3 + 1] = normalized[i][1];
            flat[i * 3 + 2] = normalized[i][2];
        }

        return flat;
    }

    /**
     * Draw hand landmarks on a canvas.
     * @param {CanvasRenderingContext2D} ctx
     * @param {Array} landmarks - 21 landmarks from MediaPipe
     * @param {number} width - Canvas width
     * @param {number} height - Canvas height
     */
    drawLandmarks(ctx, landmarks, width, height) {
        if (!landmarks) return;

        ctx.clearRect(0, 0, width, height);

        // Hand connections
        const connections = [
            [0,1],[1,2],[2,3],[3,4],       // Thumb
            [0,5],[5,6],[6,7],[7,8],       // Index
            [0,9],[9,10],[10,11],[11,12],  // Middle
            [0,13],[13,14],[14,15],[15,16],// Ring
            [0,17],[17,18],[18,19],[19,20],// Pinky
            [5,9],[9,13],[13,17]           // Palm
        ];

        // Draw connections
        ctx.strokeStyle = 'rgba(0, 212, 255, 0.6)';
        ctx.lineWidth = 2;
        for (const [start, end] of connections) {
            ctx.beginPath();
            ctx.moveTo(landmarks[start].x * width, landmarks[start].y * height);
            ctx.lineTo(landmarks[end].x * width, landmarks[end].y * height);
            ctx.stroke();
        }

        // Draw landmarks
        for (let i = 0; i < landmarks.length; i++) {
            const x = landmarks[i].x * width;
            const y = landmarks[i].y * height;

            ctx.beginPath();
            ctx.arc(x, y, i === 0 ? 6 : 4, 0, 2 * Math.PI);
            ctx.fillStyle = i === 0 ? '#ff5252' : '#00d4ff';
            ctx.fill();
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    }

    /**
     * Load an external script dynamically.
     */
    _loadScript(src) {
        return new Promise((resolve, reject) => {
            if (document.querySelector(`script[src="${src}"]`)) {
                resolve();
                return;
            }
            const script = document.createElement('script');
            script.src = src;
            script.onload = resolve;
            script.onerror = reject;
            document.head.appendChild(script);
        });
    }
}

// Export for use
window.LandmarkExtractor = LandmarkExtractor;
