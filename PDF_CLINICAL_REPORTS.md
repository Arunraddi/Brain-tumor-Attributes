<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MedCare Health Assistant</title>
    <link rel="stylesheet" href="styles.css">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <!-- LiveKit Client SDK -->
    <script src="https://cdn.jsdelivr.net/npm/livekit-client@1.15.13/dist/livekit-client.umd.min.js"></script>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <header class="header">
            <div class="header-content">
                <div class="logo">
                    <i class="fas fa-file-medical-alt"></i>
                    <h1>Clinical Report Assistant</h1>
                </div>
                <p class="subtitle">AI-powered analysis of your clinical reports</p>
            </div>
        </header>

        <!-- Main Content -->
        <main class="main-content">
            <!-- Connection Status -->
            <div class="status-card" id="statusCard">
                <div class="status-indicator" id="statusIndicator">
                    <i class="fas fa-circle"></i>
                </div>
                <span id="statusText">Ready to connect</span>
            </div>

            <!-- Voice Interface -->
            <div class="voice-interface">
                <div class="voice-controls">
                    <button id="connectBtn" class="btn btn-primary">
                        <i class="fas fa-phone"></i>
                        Connect to Assistant
                    </button>
                    <button id="disconnectBtn" class="btn btn-secondary" disabled>
                        <i class="fas fa-phone-slash"></i>
                        Disconnect
                    </button>
                </div>

                <!-- Voice Activity Indicator -->
                <div class="voice-activity" id="voiceActivity">
                    <div class="wave-container">
                        <div class="wave"></div>
                        <div class="wave"></div>
                        <div class="wave"></div>
                        <div class="wave"></div>
                        <div class="wave"></div>
                    </div>
                    <p id="voiceStatus">Click connect to start talking with your healthcare assistant</p>
                </div>

                <!-- Audio Controls -->
                <div class="audio-controls">
                    <div class="control-group">
                        <label for="micVolume">Microphone Volume</label>
                        <input type="range" id="micVolume" min="0" max="100" value="80">
                    </div>
                    <div class="control-group">
                        <label for="speakerVolume">Speaker Volume</label>
                        <input type="range" id="speakerVolume" min="0" max="100" value="80">
                    </div>
                </div>
            </div>

            <!-- PDF Upload Section -->
            <div class="pdf-upload-section">
                <h3>Clinical Report Upload</h3>
                <div class="upload-area" id="uploadArea">
                    <div class="upload-content">
                        <i class="fas fa-file-pdf"></i>
                        <p>Drop your clinical report PDF here or click to browse</p>
                        <input type="file" id="pdfInput" accept=".pdf" multiple style="display: none;">
                        <button type="button" class="btn btn-upload" onclick="document.getElementById('pdfInput').click()">
                            <i class="fas fa-upload"></i>
                            Choose PDF Files
                        </button>
                    </div>
                </div>
                <div class="uploaded-files" id="uploadedFiles">
                    <h4>Uploaded Clinical Reports</h4>
                    <div class="file-list" id="fileList">
                        <p class="no-files">No clinical reports uploaded yet</p>
                    </div>
                </div>
            </div>

            <!-- Quick Actions -->
            <div class="quick-actions">
                <h3>Quick Actions</h3>
                <div class="action-buttons">
                    <button class="action-btn" data-action="appointment">
                        <i class="fas fa-flask"></i>
                        Lab Results
                    </button>
                    <button class="action-btn" data-action="symptoms">
                        <i class="fas fa-file-medical"></i>
                        Report Analysis
                    </button>
                    <button class="action-btn" data-action="emergency">
                        <i class="fas fa-exclamation-triangle"></i>
                        Urgent Findings
                    </button>
                    <button class="action-btn" data-action="wellness">
                        <i class="fas fa-heart"></i>
                        Health Recommendations
                    </button>
                </div>
            </div>

            <!-- Information Panel -->
            <div class="info-panel">
                <h3>About This Service</h3>
                <div class="info-content">
                    <div class="info-item">
                        <i class="fas fa-shield-alt"></i>
                        <div>
                            <h4>HIPAA Compliant</h4>
                            <p>Your clinical reports and health information are protected</p>
                        </div>
                    </div>
                    <div class="info-item">
                        <i class="fas fa-file-medical"></i>
                        <div>
                            <h4>Report Analysis</h4>
                            <p>AI-powered analysis of lab results, imaging, and clinical findings</p>
                        </div>
                    </div>
                    <div class="info-item">
                        <i class="fas fa-exclamation-triangle"></i>
                        <div>
                            <h4>Medical Disclaimer</h4>
                            <p>This is not a substitute for professional medical advice</p>
                        </div>
                    </div>
                </div>
            </div>
        </main>

        <!-- Footer -->
        <footer class="footer">
            <p>&copy; 2024 Clinical Report Assistant. This service provides analysis of uploaded clinical reports only and is not a substitute for professional medical advice.</p>
        </footer>
    </div>

    <!-- Loading Overlay -->
    <div class="loading-overlay" id="loadingOverlay">
        <div class="loading-spinner">
            <i class="fas fa-spinner fa-spin"></i>
            <p>Connecting to healthcare assistant...</p>
        </div>
    </div>

    <script src="config.js"></script>
    <script src="app.js"></script>
</body>
</html>
