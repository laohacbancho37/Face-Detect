# Face Recognition System - Project Structure

```
face_recognition_system/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application entry point
│   ├── config.py               # Configuration management
│   ├── models/
│   │   ├── __init__.py
│   │   ├── face_detector.py   # Face detection module
│   │   ├── face_embedder.py   # Face embedding extraction
│   │   ├── face_matcher.py    # Face matching logic
│   │   └── face_tracker.py    # Multi-face tracking
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py           # API endpoints
│   │   ├── websocket.py       # WebSocket for live stream
│   │   └── schemas.py          # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── video_stream.py    # RTSP stream handler
│   │   ├── face_service.py    # Face recognition service
│   │   ├── storage_service.py # Profile storage management
│   │   └── cache_service.py   # Redis caching
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── image_utils.py     # Image preprocessing
│   │   ├── logger.py           # Logging configuration
│   │   └── security.py        # Authentication helpers
│   └── database/
│       ├── __init__.py
│       ├── models.py           # SQLAlchemy models
│       └── crud.py             # Database operations
├── web/
│   ├── index.html              # Main UI
│   ├── register.html           # Registration page
│   ├── live.html               # Live recognition page
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css
│   │   ├── js/
│   │   │   ├── app.js
│   │   │   └── websocket.js
│   │   └── img/
│   └── templates/
├── storage_data/               # Face profiles storage
│   └── {user_id}/
│       ├── profile.json        # User metadata
│       ├── face_embedding.npy # Face embeddings
│       └── images/             # Original images
├── models/                     # Pre-trained models
│   ├── buffalo_l/
│   └── download_models.py
├── logs/                       # Application logs
├── tests/
│   ├── test_detection.py
│   ├── test_matching.py
│   └── test_api.py
├── scripts/
│   ├── setup_windows.bat      # Windows setup script
│   └── download_models.py     # Model download script
├── .env.example               # Environment variables template
├── .env                       # Environment configuration
├── requirements.txt           # Pip dependencies
├── environment.yml            # Conda environment
├── config.yaml               # Application configuration
├── README.md
└── run_windows.bat           # Windows startup script
```

## Default Parameters

- **Detection Threshold:** 0.6
- **Recognition Threshold:** 0.45 (cosine similarity)
- **Input Image Size:** 640x640 (detection), 112x112 (recognition)
- **FPS Target:** 15-30 fps
- **Max Faces:** 10
- **Embedding Size:** 512 dimensions
- **Cache TTL:** 300 seconds