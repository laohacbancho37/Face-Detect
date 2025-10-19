// Face Recognition System - Main JavaScript
let ws = null;
let isStreaming = false;
let canvas = null;
let ctx = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    canvas = document.getElementById('videoCanvas');
    ctx = canvas.getContext('2d');
    
    // Set canvas size
    canvas.width = 800;
    canvas.height = 600;
    
    // Load initial data
    loadProfiles();
    updateStats();
    
    // Setup event listeners
    setupEventListeners();
});

function setupEventListeners() {
    // Register form
    document.getElementById('registerForm').addEventListener('submit', registerFace);
    
    // Settings form
    document.getElementById('settingsForm').addEventListener('submit', saveSettings);
    
    // Image source radio buttons
    document.querySelectorAll('input[name="imageSource"]').forEach(radio => {
        radio.addEventListener('change', function() {
            if (this.id === 'uploadOption') {
                document.getElementById('uploadSection').style.display = 'block';
                document.getElementById('cameraSection').style.display = 'none';
            } else {
                document.getElementById('uploadSection').style.display = 'none';
                document.getElementById('cameraSection').style.display = 'block';
                startCameraForCapture();
            }
        });
    });
    
    // File upload preview
    document.getElementById('uploadImage').addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = function(e) {
                const preview = document.getElementById('previewImage');
                preview.src = e.target.result;
                preview.style.display = 'block';
            };
            reader.readAsDataURL(file);
        }
    });
    
    // Threshold sliders
    document.getElementById('detectionThreshold').addEventListener('input', function() {
        document.getElementById('detectionValue').textContent = this.value;
    });
    
    document.getElementById('recognitionThreshold').addEventListener('input', function() {
        document.getElementById('recognitionValue').textContent = this.value;
    });
}

// Tab navigation
function showTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.style.display = 'none';
    });
    
    // Show selected tab
    document.getElementById(tabName + 'Tab').style.display = 'block';
    
    // Update nav links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });
    event.target.classList.add('active');
}

// WebSocket connection
function startStream() {
    if (isStreaming) return;
    
    const wsUrl = `ws://${window.location.host}/ws/live`;
    ws = new WebSocket(wsUrl);
    
    ws.onopen = function() {
        console.log('WebSocket connected');
        isStreaming = true;
        updateConnectionStatus(true);
    };
    
    ws.onmessage = function(event) {
        const message = JSON.parse(event.data);
        
        if (message.type === 'frame') {
            displayFrame(message.data);
            updateFaceInfo(message.data.faces);
            updateFPS(message.data.fps);
        } else if (message.type === 'error') {
            console.error('WebSocket error:', message.message);
            showAlert('danger', message.message);
        }
    };
    
    ws.onclose = function() {
        console.log('WebSocket disconnected');
        isStreaming = false;
        updateConnectionStatus(false);
    };
    
    ws.onerror = function(error) {
        console.error('WebSocket error:', error);
        showAlert('danger', 'Connection error occurred');
    };
}

function stopStream() {
    if (ws) {
        ws.close();
        ws = null;
    }
    isStreaming = false;
    updateConnectionStatus(false);
    
    // Clear canvas
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function displayFrame(data) {
    const img = new Image();
    img.onload = function() {
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        // Draw image to fit canvas
        const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
        const x = (canvas.width / 2) - (img.width / 2) * scale;
        const y = (canvas.height / 2) - (img.height / 2) * scale;
        
        ctx.drawImage(img, x, y, img.width * scale, img.height * scale);
    };
    img.src = data.image;
}

function updateFaceInfo(faces) {
    const container = document.getElementById('faceInfoContainer');
    container.innerHTML = '';
    
    document.getElementById('faceCount').textContent = faces.length;
    
    faces.forEach(face => {
        const faceDiv = document.createElement('div');
        faceDiv.className = 'face-info';
        
        let identity = 'Unknown';
        let confidence = 0;
        
        if (face.identity) {
            identity = face.identity.name;
            confidence = face.identity.confidence;
        }
        
        faceDiv.innerHTML = `
            <strong>Track ID:</strong> ${face.track_id || 'N/A'} | 
            <strong>Identity:</strong> ${identity} | 
            <strong>Confidence:</strong> ${(confidence * 100).toFixed(1)}%
        `;
        
        container.appendChild(faceDiv);
    });
}

function updateConnectionStatus(connected) {
    const indicator = document.getElementById('connectionStatus');
    const text = document.getElementById('connectionText');
    
    if (connected) {
        indicator.className = 'status-indicator status-connected';
        text.textContent = 'Connected';
    } else {
        indicator.className = 'status-indicator status-disconnected';
        text.textContent = 'Disconnected';
    }
}

function updateFPS(fps) {
    document.getElementById('fps').textContent = fps || 0;
}

// Registration functions
async function registerFace(event) {
    event.preventDefault();
    
    const formData = new FormData();
    formData.append('name', document.getElementById('registerName').value);
    
    const userId = document.getElementById('registerUserId').value;
    if (userId) {
        formData.append('user_id', userId);
    }
    
    const department = document.getElementById('registerDepartment').value;
    if (department) {
        formData.append('metadata', JSON.stringify({department: department}));
    }
    
    // Check image source
    const isUpload = document.getElementById('uploadOption').checked;
    
    if (isUpload) {
        const fileInput = document.getElementById('uploadImage');
        if (fileInput.files.length === 0) {
            showAlert('warning', 'Please select an image file');
            return;
        }
        formData.append('image', fileInput.files[0]);
    } else {
        formData.append('capture_from_camera', 'true');
    }
    
    try {
        const response = await fetch('/api/register', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            showAlert('success', `Successfully registered ${result.user_id}`);
            document.getElementById('registerForm').reset();
            document.getElementById('previewImage').style.display = 'none';
            loadProfiles();
        } else {
            showAlert('danger', result.error || 'Registration failed');
        }
    } catch (error) {
        console.error('Registration error:', error);
        showAlert('danger', 'Failed to register face');
    }
}

// Profile management
async function loadProfiles() {
    try {
        const response = await fetch('/api/profiles');
        const profiles = await response.json();
        
        document.getElementById('profileCount').textContent = profiles.length;
        
        const container = document.getElementById('profilesList');
        container.innerHTML = '';
        
        profiles.forEach(profile => {
            const card = document.createElement('div');
            card.className = 'col-md-4 mb-3';
            card.innerHTML = `
                <div class="card profile-card">
                    <div class="card-body">
                        <h5 class="card-title">${profile.name}</h5>
                        <p class="card-text">
                            <small class="text-muted">
                                ID: ${profile.user_id}<br>
                                Faces: ${profile.face_count}<br>
                                Created: ${new Date(profile.created_at).toLocaleDateString()}
                            </small>
                        </p>
                        <button class="btn btn-sm btn-danger" onclick="deleteProfile('${profile.user_id}')">
                            <i class="fas fa-trash"></i> Delete
                        </button>
                    </div>
                </div>
            `;
            container.appendChild(card);
        });
    } catch (error) {
        console.error('Load profiles error:', error);
        showAlert('danger', 'Failed to load profiles');
    }
}

async function deleteProfile(userId) {
    if (!confirm(`Delete profile ${userId}?`)) return;
    
    try {
        const response = await fetch(`/api/profile/${userId}`, {
            method: 'DELETE'
        });
        
        const result = await response.json();
        
        if (result.success) {
            showAlert('success', `Profile ${userId} deleted`);
            loadProfiles();
        } else {
            showAlert('danger', 'Failed to delete profile');
        }
    } catch (error) {
        console.error('Delete profile error:', error);
        showAlert('danger', 'Failed to delete profile');
    }
}

// Camera functions
function startCameraForCapture() {
    const video = document.getElementById('cameraVideo');
    
    navigator.mediaDevices.getUserMedia({ video: true })
        .then(stream => {
            video.srcObject = stream;
        })
        .catch(error => {
            console.error('Camera error:', error);
            showAlert('danger', 'Failed to access camera');
        });
}

function captureFromCamera() {
    const video = document.getElementById('cameraVideo');
    const canvas = document.getElementById('cameraCanvas');
    const context = canvas.getContext('2d');
    
    context.drawImage(video, 0, 0, 320, 240);
    
    showAlert('info', 'Image captured from camera');
}

function captureSnapshot() {
    // Save current canvas as image
    canvas.toBlob(function(blob) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `snapshot_${Date.now()}.jpg`;
        a.click();
        URL.revokeObjectURL(url);
    }, 'image/jpeg');
}

// Settings
async function saveSettings(event) {
    event.preventDefault();
    
    const settings = {
        detection_threshold: parseFloat(document.getElementById('detectionThreshold').value),
        recognition_threshold: parseFloat(document.getElementById('recognitionThreshold').value),
        target_fps: parseInt(document.getElementById('targetFPS').value),
        max_faces: parseInt(document.getElementById('maxFaces').value)
    };
    
    // In a real implementation, save to backend
    localStorage.setItem('faceRecognitionSettings', JSON.stringify(settings));
    
    showAlert('success', 'Settings saved successfully');
}

// Utility functions
function showAlert(type, message) {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show position-fixed top-0 start-50 translate-middle-x mt-3`;
    alertDiv.style.zIndex = 9999;
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    document.body.appendChild(alertDiv);
    
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

async function updateStats() {
    try {
        const response = await fetch('/health');
        const health = await response.json();
        
        // Update connection status based on health
        if (health.status === 'healthy') {
            console.log('System healthy');
        }
    } catch (error) {
        console.error('Health check error:', error);
    }
    
    // Repeat every 10 seconds
    setTimeout(updateStats, 10000);
}