// ISL Translator Dashboard JavaScript

class ISLTranslatorApp {
    constructor() {
        this.ws = null;
        this.sessionId = null;
        this.videoStream = null;
        this.isSessionActive = false;
        this.config = {
            fontSize: 24,
            confidenceThreshold: 0.7,
            enableAudio: true,
            highContrast: false,
            showLandmarks: true,
            showConfidence: true
        };
        
        this.initializeElements();
        this.attachEventListeners();
        this.connectWebSocket();
    }
    
    initializeElements() {
        // Video elements
        this.videoFeed = document.getElementById('video-feed');
        this.landmarkOverlay = document.getElementById('landmark-overlay');
        
        // Control buttons
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.settingsBtn = document.getElementById('settings-btn');
        this.clearHistoryBtn = document.getElementById('clear-history-btn');
        
        // Translation display
        this.translationText = document.getElementById('translation-text');
        this.confidenceFill = document.getElementById('confidence-fill');
        this.confidenceText = document.getElementById('confidence-text');
        this.confidenceIndicator = document.getElementById('confidence-indicator');
        this.historyList = document.getElementById('history-list');
        
        // Status indicator
        this.statusDot = document.getElementById('status-dot');
        this.statusText = document.getElementById('status-text');
        
        // Modals
        this.settingsModal = document.getElementById('settings-modal');
        this.errorModal = document.getElementById('error-modal');
        this.errorMessage = document.getElementById('error-message');
        
        // Settings controls
        this.fontSizeSlider = document.getElementById('font-size-slider');
        this.fontSizeValue = document.getElementById('font-size-value');
        this.confidenceThresholdSlider = document.getElementById('confidence-threshold');
        this.confidenceThresholdValue = document.getElementById('confidence-value');
        this.enableAudioCheckbox = document.getElementById('enable-audio');
        this.highContrastCheckbox = document.getElementById('high-contrast');
        this.showLandmarksCheckbox = document.getElementById('show-landmarks');
        this.showConfidenceCheckbox = document.getElementById('show-confidence');
    }
    
    attachEventListeners() {
        // Control buttons
        this.startBtn.addEventListener('click', () => this.startSession());
        this.stopBtn.addEventListener('click', () => this.stopSession());
        this.settingsBtn.addEventListener('click', () => this.openSettings());
        this.clearHistoryBtn.addEventListener('click', () => this.clearHistory());
        
        // Settings modal
        document.getElementById('close-settings').addEventListener('click', () => this.closeSettings());
        document.getElementById('save-settings').addEventListener('click', () => this.saveSettings());
        
        // Error modal
        document.getElementById('close-error').addEventListener('click', () => this.closeError());
        document.getElementById('dismiss-error').addEventListener('click', () => this.closeError());
        
        // Settings sliders
        this.fontSizeSlider.addEventListener('input', (e) => {
            this.fontSizeValue.textContent = `${e.target.value}px`;
        });
        
        this.confidenceThresholdSlider.addEventListener('input', (e) => {
            this.confidenceThresholdValue.textContent = `${Math.round(e.target.value * 100)}%`;
        });
        
        // Keyboard navigation
        document.addEventListener('keydown', (e) => this.handleKeyboard(e));
        
        // Close modals on outside click
        this.settingsModal.addEventListener('click', (e) => {
            if (e.target === this.settingsModal) this.closeSettings();
        });
        this.errorModal.addEventListener('click', (e) => {
            if (e.target === this.errorModal) this.closeError();
        });
    }
    
    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws/new`;
        
        this.ws = new WebSocket(wsUrl);
        
        this.ws.onopen = () => {
            this.updateStatus('connected', 'Connected');
            console.log('WebSocket connected');
        };
        
        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            this.handleWebSocketMessage(data);
        };
        
        this.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
            this.showError('Connection error. Please refresh the page.');
        };
        
        this.ws.onclose = () => {
            this.updateStatus('disconnected', 'Disconnected');
            console.log('WebSocket disconnected');
            // Attempt reconnection after 3 seconds
            setTimeout(() => this.connectWebSocket(), 3000);
        };
    }
    
    handleWebSocketMessage(data) {
        switch (data.type) {
            case 'session_created':
                this.sessionId = data.session_id;
                console.log('Session created:', this.sessionId);
                break;
                
            case 'session_started':
                this.isSessionActive = true;
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                this.startVideoCapture();
                break;
                
            case 'session_stopped':
                this.isSessionActive = false;
                this.startBtn.disabled = false;
                this.stopBtn.disabled = true;
                this.stopVideoCapture();
                break;
                
            case 'landmarks_detected':
                if (this.config.showLandmarks) {
                    this.drawLandmarks(data.landmarks);
                }
                break;
                
            case 'translation_result':
                this.displayTranslation(data);
                this.addToHistory(data);
                break;
                
            case 'detection_lost':
                this.showWarning(data.message);
                break;
                
            case 'error':
                this.showError(data.message);
                break;
                
            case 'config_updated':
                console.log('Configuration updated');
                break;
                
            case 'pong':
                // Heartbeat response
                break;
        }
    }
    
    async startSession() {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            this.showError('Not connected to server. Please wait...');
            return;
        }
        
        this.ws.send(JSON.stringify({ type: 'start_session' }));
    }
    
    stopSession() {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'stop_session' }));
        }
    }
    
    async startVideoCapture() {
        try {
            this.videoStream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' }
            });
            this.videoFeed.srcObject = this.videoStream;
            
            // Start sending frames
            this.frameInterval = setInterval(() => this.captureAndSendFrame(), 100); // 10 FPS
        } catch (error) {
            this.showError('Camera access denied. Please grant camera permissions.');
            this.stopSession();
        }
    }
    
    stopVideoCapture() {
        if (this.videoStream) {
            this.videoStream.getTracks().forEach(track => track.stop());
            this.videoStream = null;
        }
        if (this.frameInterval) {
            clearInterval(this.frameInterval);
            this.frameInterval = null;
        }
    }
    
    captureAndSendFrame() {
        if (!this.isSessionActive || !this.videoFeed.videoWidth) return;
        
        const canvas = document.createElement('canvas');
        canvas.width = this.videoFeed.videoWidth;
        canvas.height = this.videoFeed.videoHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(this.videoFeed, 0, 0);
        
        canvas.toBlob((blob) => {
            const reader = new FileReader();
            reader.onloadend = () => {
                const base64data = reader.result.split(',')[1];
                if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                    this.ws.send(JSON.stringify({
                        type: 'process_frame',
                        frame: base64data
                    }));
                }
            };
            reader.readAsDataURL(blob);
        }, 'image/jpeg', 0.8);
    }
    
    drawLandmarks(landmarks) {
        const canvas = this.landmarkOverlay;
        const ctx = canvas.getContext('2d');
        
        // Set canvas size to match video
        canvas.width = this.videoFeed.videoWidth;
        canvas.height = this.videoFeed.videoHeight;
        
        // Clear previous landmarks
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        // Draw hand landmarks
        if (landmarks.hand_landmarks) {
            ctx.fillStyle = '#00ff00';
            landmarks.hand_landmarks.forEach(point => {
                const x = point[0] * canvas.width;
                const y = point[1] * canvas.height;
                ctx.beginPath();
                ctx.arc(x, y, 3, 0, 2 * Math.PI);
                ctx.fill();
            });
        }
        
        // Draw pose landmarks
        if (landmarks.pose_landmarks) {
            ctx.fillStyle = '#ff0000';
            landmarks.pose_landmarks.forEach(point => {
                const x = point[0] * canvas.width;
                const y = point[1] * canvas.height;
                ctx.beginPath();
                ctx.arc(x, y, 4, 0, 2 * Math.PI);
                ctx.fill();
            });
        }
    }
    
    displayTranslation(data) {
        this.translationText.textContent = data.text;
        this.translationText.style.fontSize = `${this.config.fontSize}px`;
        
        // Announce translation to screen readers
        this.announceToScreenReader(`Translation: ${data.text}`);
        
        if (this.config.showConfidence) {
            const confidencePercent = Math.round(data.confidence * 100);
            this.confidenceFill.style.width = `${confidencePercent}%`;
            this.confidenceText.textContent = `${confidencePercent}%`;
            this.confidenceIndicator.style.display = 'flex';
            
            // Color code confidence
            if (data.confidence >= 0.8) {
                this.confidenceFill.style.background = '#10b981';
            } else if (data.confidence >= 0.6) {
                this.confidenceFill.style.background = '#f59e0b';
            } else {
                this.confidenceFill.style.background = '#ef4444';
            }
        } else {
            this.confidenceIndicator.style.display = 'none';
        }
    }
    
    addToHistory(data) {
        // Skip duplicate consecutive entries
        if (this._lastHistoryText === data.text) return;
        this._lastHistoryText = data.text;

        const historyItem = document.createElement('div');
        historyItem.className = 'history-item';
        historyItem.innerHTML = `
            <span class="history-text">${data.text}</span>
            <span class="history-confidence">${Math.round(data.confidence * 100)}%</span>
        `;
        this.historyList.insertBefore(historyItem, this.historyList.firstChild);
        
        // Limit history to 20 items
        while (this.historyList.children.length > 20) {
            this.historyList.removeChild(this.historyList.lastChild);
        }
    }
    
    clearHistory() {
        this.historyList.innerHTML = '';
        this.translationText.textContent = 'Ready to translate...';
        this.confidenceFill.style.width = '0%';
        this.confidenceText.textContent = '0%';
    }
    
    openSettings() {
        // Load current settings
        this.fontSizeSlider.value = this.config.fontSize;
        this.fontSizeValue.textContent = `${this.config.fontSize}px`;
        this.confidenceThresholdSlider.value = this.config.confidenceThreshold;
        this.confidenceThresholdValue.textContent = `${Math.round(this.config.confidenceThreshold * 100)}%`;
        this.enableAudioCheckbox.checked = this.config.enableAudio;
        this.highContrastCheckbox.checked = this.config.highContrast;
        this.showLandmarksCheckbox.checked = this.config.showLandmarks;
        this.showConfidenceCheckbox.checked = this.config.showConfidence;
        
        this.settingsModal.classList.add('active');
        this.settingsModal.setAttribute('aria-hidden', 'false');
    }
    
    closeSettings() {
        this.settingsModal.classList.remove('active');
        this.settingsModal.setAttribute('aria-hidden', 'true');
    }
    
    saveSettings() {
        // Update config
        this.config.fontSize = parseInt(this.fontSizeSlider.value);
        this.config.confidenceThreshold = parseFloat(this.confidenceThresholdSlider.value);
        this.config.enableAudio = this.enableAudioCheckbox.checked;
        this.config.highContrast = this.highContrastCheckbox.checked;
        this.config.showLandmarks = this.showLandmarksCheckbox.checked;
        this.config.showConfidence = this.showConfidenceCheckbox.checked;
        
        // Apply high contrast mode
        if (this.config.highContrast) {
            document.body.classList.add('high-contrast');
        } else {
            document.body.classList.remove('high-contrast');
        }
        
        // Send config to server
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'update_config',
                config: this.config
            }));
        }
        
        this.closeSettings();
    }
    
    showError(message) {
        this.errorMessage.textContent = message;
        this.errorModal.classList.add('active');
        this.errorModal.setAttribute('aria-hidden', 'false');
    }
    
    closeError() {
        this.errorModal.classList.remove('active');
        this.errorModal.setAttribute('aria-hidden', 'true');
    }
    
    showWarning(message) {
        console.warn(message);
        // Could add a toast notification here
    }
    
    updateStatus(status, text) {
        this.statusText.textContent = text;
        if (status === 'connected') {
            this.statusDot.classList.add('connected');
        } else {
            this.statusDot.classList.remove('connected');
        }
    }
    
    handleKeyboard(e) {
        // Escape key closes modals
        if (e.key === 'Escape') {
            this.closeSettings();
            this.closeError();
        }
        
        // Keyboard shortcuts
        if (e.ctrlKey || e.metaKey) {
            switch (e.key) {
                case 's':
                    e.preventDefault();
                    if (!this.isSessionActive) {
                        this.startSession();
                    } else {
                        this.stopSession();
                    }
                    break;
                case ',':
                    e.preventDefault();
                    this.openSettings();
                    break;
            }
        }
        
        // Tab navigation enhancement
        if (e.key === 'Tab') {
            document.body.classList.add('keyboard-nav');
        }
    }
    
    // Announce to screen readers
    announceToScreenReader(message) {
        const announcement = document.createElement('div');
        announcement.setAttribute('role', 'status');
        announcement.setAttribute('aria-live', 'polite');
        announcement.className = 'sr-only';
        announcement.textContent = message;
        document.body.appendChild(announcement);
        setTimeout(() => document.body.removeChild(announcement), 1000);
    }
}

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.islApp = new ISLTranslatorApp();
});
