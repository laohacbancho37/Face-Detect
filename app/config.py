"""
Configuration management for Face Recognition System
"""
import os
from typing import Optional, List
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field, validator
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings with validation"""
    
    # Application
    app_name: str = Field(default="Face Recognition System", env="APP_NAME")
    app_version: str = Field(default="1.0.0", env="APP_VERSION")
    debug: bool = Field(default=False, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_prefix: str = Field(default="/api", env="API_PREFIX")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080"],
        env="CORS_ORIGINS"
    )
    
    # Camera Configuration
    camera_ip: str = Field(default="192.168.1.195", env="CAMERA_IP")
    camera_user: str = Field(default="admin", env="CAMERA_USER")
    camera_password: str = Field(default="Admin1234@", env="CAMERA_PASSWORD")
    rtsp_url: str = Field(
        default="rtsp://admin:Admin1234%40@192.168.1.195:554/live/ch00_0",
        env="RTSP_URL"
    )
    go2rtc_url: str = Field(default="http://localhost:1984", env="GO2RTC_URL")
    
    # Face Recognition Parameters
    detection_threshold: float = Field(default=0.6, env="DETECTION_THRESHOLD")
    recognition_threshold: float = Field(default=0.45, env="RECOGNITION_THRESHOLD")
    max_faces: int = Field(default=10, env="MAX_FACES")
    embedding_size: int = Field(default=512, env="EMBEDDING_SIZE")
    face_min_size: int = Field(default=40, env="FACE_MIN_SIZE")
    input_size_detection: int = Field(default=640, env="INPUT_SIZE_DETECTION")
    input_size_recognition: int = Field(default=112, env="INPUT_SIZE_RECOGNITION")
    
    # Video Processing
    target_fps: int = Field(default=15, env="TARGET_FPS")
    frame_skip: int = Field(default=2, env="FRAME_SKIP")
    video_buffer_size: int = Field(default=10, env="VIDEO_BUFFER_SIZE")
    
    # Storage Configuration
    storage_path: Path = Field(default=Path("./storage_data"), env="STORAGE_PATH")
    model_path: Path = Field(default=Path("./models"), env="MODEL_PATH")
    log_path: Path = Field(default=Path("./logs"), env="LOG_PATH")
    upload_max_size: int = Field(default=10485760, env="UPLOAD_MAX_SIZE")  # 10MB
    
    # Database
    database_url: str = Field(
        default="sqlite:///./face_recognition.db",
        env="DATABASE_URL"
    )
    redis_url: Optional[str] = Field(default=None, env="REDIS_URL")
    cache_ttl: int = Field(default=300, env="CACHE_TTL")
    
    # Security
    secret_key: str = Field(
        default="your-secret-key-change-this-in-production",
        env="SECRET_KEY"
    )
    algorithm: str = Field(default="HS256", env="ALGORITHM")
    access_token_expire_minutes: int = Field(
        default=30,
        env="ACCESS_TOKEN_EXPIRE_MINUTES"
    )
    api_key: Optional[str] = Field(default=None, env="API_KEY")
    
    # Performance
    workers: int = Field(default=4, env="WORKERS")
    max_connections: int = Field(default=100, env="MAX_CONNECTIONS")
    connection_timeout: int = Field(default=30, env="CONNECTION_TIMEOUT")
    
    # Monitoring
    enable_metrics: bool = Field(default=True, env="ENABLE_METRICS")
    metrics_port: int = Field(default=9090, env="METRICS_PORT")
    
    @validator("storage_path", "model_path", "log_path", pre=True)
    def validate_path(cls, v):
        """Ensure paths exist"""
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @validator("cors_origins", pre=True)
    def validate_cors_origins(cls, v):
        """Parse CORS origins from string"""
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()

# Model configurations
MODEL_CONFIGS = {
    "detector": {
        "name": "buffalo_l",
        "backend": "insightface",
        "model_file": "det_10g.onnx",
        "input_size": (640, 640),
        "threshold": settings.detection_threshold
    },
    "recognizer": {
        "name": "buffalo_l",
        "backend": "insightface", 
        "model_file": "w600k_r50.onnx",
        "input_size": (112, 112),
        "embedding_dim": settings.embedding_size,
        "threshold": settings.recognition_threshold
    },
    "aligner": {
        "name": "2d106det",
        "backend": "insightface",
        "model_file": "2d106det.onnx"
    }
}

# Logging configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        },
        "detailed": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
            "level": settings.log_level
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "detailed",
            "filename": str(settings.log_path / "app.log"),
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
            "level": "INFO"
        }
    },
    "root": {
        "level": settings.log_level,
        "handlers": ["console", "file"]
    }
}