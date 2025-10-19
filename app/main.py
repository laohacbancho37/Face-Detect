"""
FastAPI main application for Face Recognition System
"""
from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Form, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any
import asyncio
from pathlib import Path
import cv2
import numpy as np
import json
from datetime import datetime
from loguru import logger

# Import modules
from .config import settings
from .api.routes import api_router
from .api.websocket import websocket_endpoint
from .services.video_stream import VideoStreamHandler, StreamConfig, AsyncVideoStream
from .services.face_service import FaceRecognitionService
from .utils.logger import setup_logging

# Setup logging
setup_logging()

# Global services
face_service: Optional[FaceRecognitionService] = None
video_stream: Optional[AsyncVideoStream] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global face_service, video_stream
    
    logger.info("Starting Face Recognition System...")
    
    try:
        # Initialize face recognition service
        face_service = FaceRecognitionService()
        await face_service.initialize()
        
        # Initialize video stream
        stream_config = StreamConfig(
            rtsp_url=settings.rtsp_url,
            use_go2rtc=True,
            target_fps=settings.target_fps,
            frame_skip=settings.frame_skip
        )
        video_stream = AsyncVideoStream(stream_config)
        await video_stream.start()
        
        logger.success("All services initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down services...")
    
    if video_stream:
        await video_stream.stop()
    
    if face_service:
        await face_service.cleanup()
    
    logger.info("Shutdown complete")

# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Mount static files
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# Include API routes
app.include_router(api_router, prefix=settings.api_prefix)

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint - serve main page"""
    with open("web/index.html", "r") as f:
        return HTMLResponse(content=f.read())

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": settings.app_version,
        "services": {
            "face_recognition": face_service is not None,
            "video_stream": video_stream is not None and video_stream.stream.is_connected
        }
    }

# WebSocket endpoint for live stream
app.websocket("/ws/live")(websocket_endpoint)

# Main entry point
if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=1 if settings.debug else settings.workers
    )