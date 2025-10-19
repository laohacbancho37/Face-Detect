"""
Pydantic schemas for API validation
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    user_id: Optional[str] = Field(None, min_length=1, max_length=50)
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)

class RegisterResponse(BaseModel):
    success: bool
    user_id: str
    message: str
    face_count: int

class RecognizeRequest(BaseModel):
    threshold: float = Field(default=0.45, ge=0.0, le=1.0)

class FaceResult(BaseModel):
    bbox: List[float]
    confidence: float
    identity: Optional[Dict[str, Any]]
    track_id: Optional[int] = None

class RecognizeResponse(BaseModel):
    success: bool
    faces: List[FaceResult]
    total_faces: int

class ProfileResponse(BaseModel):
    user_id: str
    name: str
    created_at: str
    updated_at: str
    face_count: int
    metadata: Dict[str, Any]

class DeleteProfileRequest(BaseModel):
    user_id: str

class WebSocketMessage(BaseModel):
    type: str
    data: Dict[str, Any]
    timestamp: float