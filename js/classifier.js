/**
 * SignClassifier — TensorFlow.js model loader and predictor.
 *
 * Loads a pre-trained MLP model that classifies 63-dim hand landmark vectors
 * into sign language alphabet letters.
 */
class SignClassifier {
    constructor() {
        this.model = null;
        this.labelMapping = null;
        this.isReady = false;

        // Smoothing: only change prediction if stable for N frames
        this.predictionHistory = [];
        this.smoothingWindow = 8;
        this.confidenceThreshold = 0.7;
    }

    /**
     * Load the TF.js model and label mapping.
     * @param {string} modelPath - Path to model.json (default: '/model/model.json')
     * @param {string} mappingPath - Path to label_mapping.json (default: '/model/label_mapping.json')
     */
    async load(modelPath = '/model/model.json', mappingPath = '/model/label_mapping.json') {
        // Load TF.js from CDN if not already loaded
        if (!window.tf) {
            await this._loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js');
        }

        // Load model
        try {
            this.model = await tf.loadLayersModel(modelPath);
            console.log('Model loaded successfully');
        } catch (err) {
            console.error('Failed to load model:', err);
            throw new Error(`Model not found at ${modelPath}. Run the training notebooks first.`);
        }

        // Load label mapping
        try {
            const response = await fetch(mappingPath);
            this.labelMapping = await response.json();
            console.log('Label mapping loaded:', this.labelMapping);
        } catch (err) {
            console.error('Failed to load label mapping:', err);
            // Fallback: assume A-Z mapping
            this.labelMapping = {};
            for (let i = 0; i < 26; i++) {
                this.labelMapping[i] = String.fromCharCode(65 + i);
            }
            console.log('Using fallback A-Z mapping');
        }

        this.isReady = true;

        // Warm up the model with a dummy prediction
        const dummy = tf.zeros([1, 63]);
        this.model.predict(dummy).dispose();
        dummy.dispose();
    }

    /**
     * Predict the sign language letter from landmarks.
     * @param {Float32Array} landmarks - 63-dim normalized landmark vector
     * @returns {{ letter: string, confidence: number, allProbabilities: Object }}
     */
    predict(landmarks) {
        if (!this.isReady) {
            throw new Error('Classifier not loaded. Call load() first.');
        }

        const inputTensor = tf.tensor2d([landmarks]);
        const prediction = this.model.predict(inputTensor);
        const probabilities = prediction.dataSync();

        // Clean up tensors
        inputTensor.dispose();
        prediction.dispose();

        // Get top prediction
        let maxIdx = 0;
        let maxProb = probabilities[0];
        for (let i = 1; i < probabilities.length; i++) {
            if (probabilities[i] > maxProb) {
                maxProb = probabilities[i];
                maxIdx = i;
            }
        }

        const letter = this.labelMapping[maxIdx] || '?';

        // Apply smoothing
        this.predictionHistory.push({ letter, confidence: maxProb });
        if (this.predictionHistory.length > this.smoothingWindow) {
            this.predictionHistory.shift();
        }

        const smoothed = this.getSmoothedPrediction();

        return {
            letter: smoothed.letter,
            confidence: smoothed.confidence,
            rawLetter: letter,
            rawConfidence: maxProb,
            allProbabilities: Object.fromEntries(
                Object.entries(this.labelMapping).map(([idx, label]) => [
                    label,
                    probabilities[parseInt(idx)]
                ])
            )
        };
    }

    /**
     * Get smoothed prediction (most common letter in recent history above threshold).
     */
    getSmoothedPrediction() {
        if (this.predictionHistory.length === 0) {
            return { letter: '?', confidence: 0 };
        }

        // Count occurrences of each letter in the history
        const counts = {};
        for (const pred of this.predictionHistory) {
            if (pred.confidence >= this.confidenceThreshold) {
                if (!counts[pred.letter]) {
                    counts[pred.letter] = { count: 0, totalConfidence: 0 };
                }
                counts[pred.letter].count++;
                counts[pred.letter].totalConfidence += pred.confidence;
            }
        }

        // Find the most common
        let bestLetter = '?';
        let bestCount = 0;
        let bestConfidence = 0;

        for (const [letter, data] of Object.entries(counts)) {
            if (data.count > bestCount) {
                bestCount = data.count;
                bestLetter = letter;
                bestConfidence = data.totalConfidence / data.count;
            }
        }

        // Only return if majority agrees
        if (bestCount >= Math.ceil(this.smoothingWindow * 0.5)) {
            return { letter: bestLetter, confidence: bestConfidence };
        }

        // Return last prediction if no consensus
        const last = this.predictionHistory[this.predictionHistory.length - 1];
        return { letter: last.letter, confidence: last.confidence };
    }

    /**
     * Reset prediction history (e.g., after appending a letter).
     */
    resetHistory() {
        this.predictionHistory = [];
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
window.SignClassifier = SignClassifier;
