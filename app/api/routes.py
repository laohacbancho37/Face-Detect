"""
API Routes for Face Recognition System
"""
from fastapi import APIRouter, HTTPException, File, UploadFile, Form, Depends, status
from fastapi.responses import JSONResponse, StreamingResponse
from typing import Optional, List, Dict, Any
import cv2
import numpy as np
import json
import base64
from datetime import datetime
from pathlib import Path
import io
from PIL import Image
from loguru import logger

from ..config import settings
from ..models.face_embedder import FaceProfile
from .schemas import (
    RegisterRequest,
    RegisterResponse,
    RecognizeRequest,
    RecognizeResponse,
    ProfileResponse,
    DeleteProfileRequest
)

api_router = APIRouter()

def get_face_service():
    """Dependency to get face service"""
    from ..main import face_service
    if not face_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face recognition service not available"
        )
    return face_service

@api_router.post("/register", response_model=RegisterResponse)
async def register_face(
    name: str = Form(...),
    user_id: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    capture_from_camera: bool = Form(False),
    metadata: Optional[str] = Form("{}")
):
    """
    Register a new face profile
    
    Args:
        name: Person's name
        user_id: Optional user ID (auto-generated if not provided)
        image: Upload image file
        capture_from_camera: Capture from live camera
        metadata: Additional metadata (JSON string)
    """
    try:
        face_service = get_face_service()
        
        # Parse metadata
        try:
            metadata_dict = json.loads(metadata)
        except:
            metadata_dict = {}
        
        # Generate user_id if not provided
        if not user_id:
            user_id = f"user_{datetime.now().timestamp():.0f}"
        
        # Process image
        face_image = None
        
        if image:
            # Process uploaded image
            contents = await image.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid image file"
                )
            
            face_image = img
            
        elif capture_from_camera:
            # Capture from live camera
            from ..main import video_stream
            
            if not video_stream:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Camera not available"
                )
            
            frame = await video_stream.get_frame()
            
            if frame is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Failed to capture from camera"
                )
            
            face_image = frame
            
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Must provide image or enable camera capture"
            )
        
        # Register face
        result = await face_service.register_face(
            user_id=user_id,
            name=name,
            image=face_image,
            metadata=metadata_dict
        )
        
        if not result["success"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.get("error", "Registration failed")
            )
        
        return RegisterResponse(
            success=True,
            user_id=user_id,
            message=f"Successfully registered {name}",
            face_count=result.get("face_count", 1)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.post("/recognize", response_model=RecognizeResponse)
async def recognize_faces(
    image: Optional[UploadFile] = File(None),
    capture_from_camera: bool = Form(False),
    threshold: float = Form(settings.recognition_threshold)
):
    """
    Recognize faces in image
    
    Args:
        image: Upload image file
        capture_from_camera: Capture from live camera
        threshold: Recognition threshold
    """
    try:
        face_service = get_face_service()
        
        # Process image
        face_image = None
        
        if image:
            # Process uploaded image
            contents = await image.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid image file"
                )
            
            face_image = img
            
        elif capture_from_camera:
            # Capture from live camera
            from ..main import video_stream
            
            if not video_stream:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Camera not available"
                )
            
            frame = await video_stream.get_frame()
            
            if frame is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Failed to capture from camera"
                )
            
            face_image = frame
            
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Must provide image or enable camera capture"
            )
        
        # Recognize faces
        results = await face_service.recognize_faces(face_image, threshold)
        
        return RecognizeResponse(
            success=True,
            faces=results,
            total_faces=len(results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recognition error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.get("/profiles", response_model=List[ProfileResponse])
async def list_profiles():
    """List all registered profiles"""
    try:
        face_service = get_face_service()
        profiles = await face_service.list_profiles()
        
        return [
            ProfileResponse(
                user_id=p["user_id"],
                name=p["name"],
                created_at=p["created_at"],
                updated_at=p["updated_at"],
                face_count=p["face_count"],
                metadata=p.get("metadata", {})
            )
            for p in profiles
        ]
        
    except Exception as e:
        logger.error(f"List profiles error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.get("/profile/{user_id}", response_model=ProfileResponse)
async def get_profile(user_id: str):
    """Get specific profile details"""
    try:
        face_service = get_face_service()
        profile = await face_service.get_profile(user_id)
        
        if not profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Profile {user_id} not found"
            )
        
        return ProfileResponse(
            user_id=profile["user_id"],
            name=profile["name"],
            created_at=profile["created_at"],
            updated_at=profile["updated_at"],
            face_count=profile["face_count"],
            metadata=profile.get("metadata", {})
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get profile error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.delete("/profile/{user_id}")
async def delete_profile(user_id: str):
    """Delete a profile"""
    try:
        face_service = get_face_service()
        result = await face_service.delete_profile(user_id)
        
        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Profile {user_id} not found"
            )
        
        return {
            "success": True,
            "message": f"Profile {user_id} deleted successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete profile error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.post("/profile/{user_id}/add-face")
async def add_face_to_profile(
    user_id: str,
    image: Optional[UploadFile] = File(None),
    capture_from_camera: bool = Form(False)
):
    """Add additional face image to existing profile"""
    try:
        face_service = get_face_service()
        
        # Process image
        face_image = None
        
        if image:
            contents = await image.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid image file"
                )
            
            face_image = img
            
        elif capture_from_camera:
            from ..main import video_stream
            
            if not video_stream:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Camera not available"
                )
            
            frame = await video_stream.get_frame()
            
            if frame is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Failed to capture from camera"
                )
            
            face_image = frame
            
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Must provide image or enable camera capture"
            )
        
        # Add face to profile
        result = await face_service.add_face_to_profile(user_id, face_image)
        
        if not result["success"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.get("error", "Failed to add face")
            )
        
        return {
            "success": True,
            "message": f"Face added to profile {user_id}",
            "face_count": result.get("face_count", 0)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Add face error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@api_router.get("/live/snapshot")
async def get_live_snapshot():
    """Get current camera snapshot"""
    try:
        from ..main import video_stream
        
        if not video_stream:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Camera not available"
            )
        
        frame = await video_stream.get_frame()
        
        if frame is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to capture frame"
            )
        
        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type="image/jpeg"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Snapshot error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )