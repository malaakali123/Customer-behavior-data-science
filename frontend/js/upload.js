/**
 * Upload Page JavaScript
 * Handles file upload, drag-and-drop, and analysis triggering
 */

// API Configuration
const API_BASE_URL = 'http://localhost:5000';

// DOM Elements
const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const removeFileBtn = document.getElementById('removeFileBtn');
const uploadProgress = document.getElementById('uploadProgress');
const progressBar = document.getElementById('progressBar');
const progressPercent = document.getElementById('progressPercent');
const analysisProgress = document.getElementById('analysisProgress');
const analysisStatus = document.getElementById('analysisStatus');
const errorMessage = document.getElementById('errorMessage');
const errorText = document.getElementById('errorText');
const analyzeBtn = document.getElementById('analyzeBtn');

// State
let selectedFile = null;
let uploadedFileId = null;

// Event Listeners
browseBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFileSelect);
removeFileBtn.addEventListener('click', removeFile);
analyzeBtn.addEventListener('click', analyzeData);

// Drag and Drop Events
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('dragover');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

uploadZone.addEventListener('click', (e) => {
    if (e.target === uploadZone || e.target.closest('.upload-icon') || e.target.closest('h3') || e.target.closest('p')) {
        fileInput.click();
    }
});

/**
 * Handle file selection from input
 */
function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

/**
 * Handle file validation and display
 */
function handleFile(file) {
    // Validate file type
    if (!file.name.endsWith('.csv')) {
        showError('Please upload a CSV file');
        return;
    }

    // Validate file size (max 10MB)
    const maxSize = 10 * 1024 * 1024; // 10MB
    if (file.size > maxSize) {
        showError('File size must be less than 10MB');
        return;
    }

    // Store file
    selectedFile = file;

    // Display file info
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);

    // Show file info, hide error
    fileInfo.classList.remove('hidden');
    errorMessage.classList.add('hidden');
    analyzeBtn.classList.remove('hidden');

    // Auto-upload file
    uploadFile();
}

/**
 * Remove selected file
 */
function removeFile() {
    selectedFile = null;
    uploadedFileId = null;
    fileInput.value = '';

    fileInfo.classList.add('hidden');
    analyzeBtn.classList.add('hidden');
    uploadProgress.classList.add('hidden');
    errorMessage.classList.add('hidden');
}

/**
 * Upload file to server
 */
async function uploadFile() {
    if (!selectedFile) return;

    // Show progress
    uploadProgress.classList.remove('hidden');
    analyzeBtn.classList.add('hidden');

    try {
        const formData = new FormData();
        formData.append('file', selectedFile);

        // Simulate progress (since we can't track real progress easily)
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += 10;
            if (progress <= 90) {
                updateProgress(progress);
            }
        }, 100);

        const response = await fetch(`${API_BASE_URL}/upload`, {
            method: 'POST',
            body: formData
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Upload failed');
        }

        const result = await response.json();
        uploadedFileId = result.file_id;

        // Complete progress
        updateProgress(100);

        // Hide progress after a moment, show analyze button
        setTimeout(() => {
            uploadProgress.classList.add('hidden');
            analyzeBtn.classList.remove('hidden');
        }, 500);

    } catch (error) {
        console.error('Upload error:', error);
        showError(error.message);
        uploadProgress.classList.add('hidden');
    }
}

/**
 * Analyze uploaded data
 */
async function analyzeData() {
    if (!uploadedFileId) {
        showError('Please upload a file first');
        return;
    }

    // Hide analyze button, show analysis progress
    analyzeBtn.classList.add('hidden');
    analysisProgress.classList.remove('hidden');
    errorMessage.classList.add('hidden');

    // Update status messages
    const statusMessages = [
        'Loading and cleaning data...',
        'Engineering features...',
        'Performing customer segmentation...',
        'Training purchase prediction model...',
        'Training churn prediction model...',
        'Generating insights...'
    ];

    let messageIndex = 0;
    const statusInterval = setInterval(() => {
        if (messageIndex < statusMessages.length) {
            analysisStatus.textContent = statusMessages[messageIndex];
            messageIndex++;
        }
    }, 3000);

    try {
        const response = await fetch(`${API_BASE_URL}/analyze`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                file_id: uploadedFileId
            })
        });

        clearInterval(statusInterval);

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Analysis failed');
        }

        const results = await response.json();

        // Store file_id in localStorage for dashboard
        localStorage.setItem('current_file_id', uploadedFileId);

        // Redirect to dashboard
        window.location.href = 'dashboard.html';

    } catch (error) {
        console.error('Analysis error:', error);
        clearInterval(statusInterval);
        analysisProgress.classList.add('hidden');
        analyzeBtn.classList.remove('hidden');
        showError(error.message);
    }
}

/**
 * Update progress bar
 */
function updateProgress(percent) {
    progressBar.style.width = `${percent}%`;
    progressPercent.textContent = `${percent}%`;
}

/**
 * Show error message
 */
function showError(message) {
    errorText.textContent = message;
    errorMessage.classList.remove('hidden');
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';

    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));

    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Initialize
console.log('Upload page initialized');
