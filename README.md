# Face Recognition System - Windows

## 📋 Tổng quan

Hệ thống nhận diện khuôn mặt realtime cho camera ONVIF/RTSP với các tính năng:
- ✅ Nhận diện multi-face với tracking
- ✅ Face alignment và embedding chất lượng cao (InsightFace/ArcFace)
- ✅ API REST và WebSocket cho live stream
- ✅ Web UI quản lý đơn giản
- ✅ Robust với khoảng cách và góc nhìn khác nhau
- ✅ Tích hợp go2rtc cho hiệu suất tối ưu

## 🛠️ Tech Stack

### Core Technologies
- **Python 3.10+** với Conda environment
- **InsightFace**: Face detection & recognition (Buffalo_L model)
- **ArcFace**: Face embedding extraction (512-dim)
- **OpenCV + PyAV**: Video processing
- **FastAPI**: REST API backend
- **WebSocket**: Real-time streaming
- **go2rtc**: RTSP proxy & WebRTC

### Models & Algorithms
- **Detection**: RetinaFace (InsightFace)
- **Alignment**: 5-point landmark alignment
- **Embedding**: ArcFace (W600K_R50)
- **Tracking**: SORT with Kalman filter
- **Matching**: Cosine similarity

## 📦 Cài đặt trên Windows

### 1. Yêu cầu hệ thống
- Windows 10/11 (64-bit)
- RAM: 8GB minimum (16GB recommended)
- CPU: Intel i5/AMD Ryzen 5 trở lên
- GPU: NVIDIA với CUDA 11.8 (optional, cho tăng tốc)
- Python: Anaconda/Miniconda đã cài đặt

### 2. Cài đặt Conda Environment

```bash
# Clone repository
git clone https://github.com/your-repo/face-recognition-system.git
cd face-recognition-system

# Tạo Conda environment
conda env create -f environment.yml

# Activate environment
conda activate face_recognition

# Cài đặt thêm dependencies nếu cần
pip install -r requirements.txt
```

### 3. Cấu hình go2rtc

Tạo file `go2rtc.yaml` trong thư mục go2rtc:

```yaml
streams:
  camera1:
    - rtsp://admin:Admin1234%40@192.168.1.195:554/live/ch00_0
    
api:
  listen: ":1984"
  
rtsp:
  listen: ":8554"
  
webrtc:
  listen: ":8555"
```

Chạy go2rtc:
```bash
# Windows
go2rtc.exe -config go2rtc.yaml
```

### 4. Download Models

```bash
# Chạy script download models
python scripts/download_models.py

# Hoặc download thủ công từ:
# https://github.com/deepinsight/insightface/tree/master/model_zoo
# Place in ./models/buffalo_l/
```

### 5. Cấu hình Environment

Tạo file `.env` từ template:

```bash
cp .env.example .env
```

Chỉnh sửa `.env` với thông tin camera của bạn:

```env
# Camera Configuration
CAMERA_IP=192.168.1.195
CAMERA_USER=admin
CAMERA_PASSWORD=Admin1234@
RTSP_URL=rtsp://admin:Admin1234%40@192.168.1.195:554/live/ch00_0

# Face Recognition Parameters
DETECTION_THRESHOLD=0.6
RECOGNITION_THRESHOLD=0.45
MAX_FACES=10
TARGET_FPS=15
```

## 🚀 Chạy ứng dụng

### Windows Batch Script

Tạo file `run_windows.bat`:

```batch
@echo off
echo Starting Face Recognition System...

REM Activate conda environment
call conda activate face_recognition

REM Start go2rtc in background
start /B go2rtc.exe -config go2rtc.yaml

REM Wait for go2rtc to start
timeout /t 3

REM Start FastAPI server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
```

Chạy:
```bash
run_windows.bat
```

### Manual Start

```bash
# Terminal 1: Start go2rtc
go2rtc.exe -config go2rtc.yaml

# Terminal 2: Start FastAPI
conda activate face_recognition
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 📡 API Endpoints

### Registration

**POST** `/api/register`
```bash
curl -X POST http://localhost:8000/api/register \
  -F "name=John Doe" \
  -F "user_id=john001" \
  -F "image=@path/to/photo.jpg" \
  -F 'metadata={"department":"IT","role":"Developer"}'
```

### Recognition

**POST** `/api/recognize`
```bash
curl -X POST http://localhost:8000/api/recognize \
  -F "image=@path/to/test.jpg" \
  -F "threshold=0.45"
```

### Live Stream

**WebSocket** `ws://localhost:8000/ws/live`

JavaScript example:
```javascript
const ws = new WebSocket('ws://localhost:8000/ws/live');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('Detected faces:', data.faces);
  // Update UI with bounding boxes and names
};
```

### Profile Management

**GET** `/api/profiles` - List all profiles
**GET** `/api/profile/{user_id}` - Get profile details
**DELETE** `/api/profile/{user_id}` - Delete profile
**POST** `/api/profile/{user_id}/add-face` - Add face to profile

## 🎯 Acceptance Criteria

### Functional Requirements
✅ Register face với upload ảnh hoặc chụp từ camera
✅ Lưu profile vào storage_data/{user_id}
✅ Live recognition với overlay realtime
✅ Multi-face detection và tracking
✅ Robust recognition với các góc độ khác nhau
✅ API endpoints hoạt động ổn định
✅ Web UI responsive và user-friendly

### Performance Requirements
✅ Detection threshold: 0.6 (adjustable)
✅ Recognition threshold: 0.45 (adjustable)
✅ FPS: 15-30 fps với 5 faces
✅ Latency: < 100ms per frame
✅ Accuracy: > 95% với good lighting

### Security Requirements
✅ Password protection qua environment variables
✅ API key authentication (optional)
✅ Secure storage của face profiles
✅ HTTPS support (production)

## 🧪 Test Cases

### 1. Registration Tests
```python
# test_registration.py
def test_register_with_upload():
    """Test đăng ký với upload ảnh"""
    
def test_register_from_camera():
    """Test đăng ký từ camera"""
    
def test_register_duplicate():
    """Test xử lý trùng lặp user_id"""
```

### 2. Recognition Tests
```python
# test_recognition.py
def test_single_face():
    """Test nhận diện 1 khuôn mặt"""
    
def test_multiple_faces():
    """Test nhận diện nhiều khuôn mặt"""
    
def test_unknown_face():
    """Test với khuôn mặt chưa đăng ký"""
```

### 3. Performance Tests
```python
# test_performance.py
def test_fps_measurement():
    """Test FPS với số lượng faces khác nhau"""
    
def test_memory_usage():
    """Test memory usage over time"""
    
def test_concurrent_requests():
    """Test concurrent API requests"""
```

## 🔧 Tuning Parameters

### Detection Parameters
- `DETECTION_THRESHOLD`: 0.5-0.7 (default: 0.6)
  - Thấp hơn: Detect nhiều faces hơn nhưng có false positives
  - Cao hơn: Chỉ detect faces rõ ràng

### Recognition Parameters
- `RECOGNITION_THRESHOLD`: 0.4-0.6 (default: 0.45)
  - Thấp hơn: Dễ match hơn nhưng có thể sai
  - Cao hơn: Chính xác hơn nhưng có thể miss

### Video Parameters
- `TARGET_FPS`: 10-30 (default: 15)
- `FRAME_SKIP`: 1-5 (default: 2)
- `VIDEO_BUFFER_SIZE`: 5-20 (default: 10)

## 📊 Monitoring & Logs

### Log Files
- Application logs: `./logs/app.log`
- Access logs: `./logs/access.log`
- Error logs: `./logs/error.log`

### Metrics
- FPS counter in live view
- Recognition confidence scores
- Processing time per frame
- Active connections count

## 🐛 Troubleshooting

### Camera Connection Issues
```bash
# Test RTSP connection
ffplay rtsp://admin:Admin1234@192.168.1.195:554/live/ch00_0

# Check go2rtc status
curl http://localhost:1984/api/streams
```

### Model Loading Issues
```bash
# Verify model files
ls -la ./models/buffalo_l/

# Required files:
# - det_10g.onnx (detection)
# - w600k_r50.onnx (recognition)
# - 2d106det.onnx (alignment)
```

### Performance Issues
- Enable GPU acceleration (CUDA)
- Reduce TARGET_FPS
- Increase FRAME_SKIP
- Reduce MAX_FACES
- Use lower resolution

## 📝 License

MIT License

## 👥 Support

For issues and questions:
- GitHub Issues: [link]
- Email: support@example.com
- Documentation: [link]