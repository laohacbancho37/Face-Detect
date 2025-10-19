"""
Face Detection and Alignment Module
Uses InsightFace for robust face detection with alignment
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import insightface
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model
import onnxruntime as ort
from pathlib import Path
from loguru import logger
from ..config import settings, MODEL_CONFIGS

@dataclass
class Face:
    """Face detection result"""
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    landmarks: Optional[np.ndarray] = None  # 5 or 106 landmarks
    embedding: Optional[np.ndarray] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    aligned_face: Optional[np.ndarray] = None
    track_id: Optional[int] = None

class FaceDetector:
    """
    Face detection with InsightFace
    Supports multiple detection backends
    """
    
    def __init__(self, model_name: str = "buffalo_l", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.detector = None
        self.app = None
        self.model_path = settings.model_path / model_name
        self.config = MODEL_CONFIGS["detector"]
        
        # Initialize detector
        self._initialize_detector()
        
    def _initialize_detector(self):
        """Initialize InsightFace detector"""
        try:
            # Create model directory if not exists
            self.model_path.mkdir(parents=True, exist_ok=True)
            
            # Initialize FaceAnalysis app
            self.app = FaceAnalysis(
                name=self.model_name,
                root=str(settings.model_path),
                providers=['CUDAExecutionProvider'] if self.device == 'cuda' 
                          else ['CPUExecutionProvider']
            )
            
            # Prepare the app with context size
            ctx_id = 0 if self.device == 'cuda' else -1
            self.app.prepare(ctx_id=ctx_id, det_size=self.config["input_size"])
            
            logger.success(f"Face detector initialized: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize face detector: {e}")
            # Fallback to basic detector
            self._initialize_fallback_detector()
    
    def _initialize_fallback_detector(self):
        """Initialize fallback OpenCV detector"""
        logger.info("Using OpenCV cascade classifier as fallback")
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(cascade_path)
    
    def detect(self, image: np.ndarray, 
               max_faces: int = 10,
               min_face_size: int = 40) -> List[Face]:
        """
        Detect faces in image
        
        Args:
            image: Input image (BGR)
            max_faces: Maximum number of faces to detect
            min_face_size: Minimum face size in pixels
            
        Returns:
            List of detected faces
        """
        faces = []
        
        try:
            if self.app:
                # Use InsightFace detection
                detected_faces = self.app.get(image, max_num=max_faces)
                
                for face_data in detected_faces:
                    # Extract face information
                    bbox = face_data.bbox.astype(int)
                    
                    # Filter by minimum size
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    if width < min_face_size or height < min_face_size:
                        continue
                    
                    face = Face(
                        bbox=bbox,
                        confidence=face_data.det_score,
                        landmarks=face_data.kps if hasattr(face_data, 'kps') else None,
                        embedding=face_data.embedding if hasattr(face_data, 'embedding') else None,
                        age=int(face_data.age) if hasattr(face_data, 'age') else None,
                        gender=face_data.gender if hasattr(face_data, 'gender') else None
                    )
                    
                    faces.append(face)
                    
            elif self.detector:
                # Fallback to OpenCV
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                detected = self.detector.detectMultiScale(
                    gray, 
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(min_face_size, min_face_size)
                )
                
                for (x, y, w, h) in detected[:max_faces]:
                    face = Face(
                        bbox=np.array([x, y, x+w, y+h]),
                        confidence=1.0,  # OpenCV doesn't provide confidence
                        landmarks=None
                    )
                    faces.append(face)
                    
        except Exception as e:
            logger.error(f"Face detection error: {e}")
            
        return faces
    
    def detect_and_align(self, image: np.ndarray,
                        target_size: Tuple[int, int] = (112, 112)) -> List[Face]:
        """
        Detect and align faces for recognition
        
        Args:
            image: Input image
            target_size: Target size for aligned faces
            
        Returns:
            List of faces with aligned images
        """
        faces = self.detect(image)
        
        for face in faces:
            if face.landmarks is not None:
                # Align face using landmarks
                aligned = self.align_face(image, face.landmarks, target_size)
                face.aligned_face = aligned
            else:
                # Simple crop and resize
                x1, y1, x2, y2 = face.bbox
                face_img = image[y1:y2, x1:x2]
                if face_img.size > 0:
                    face.aligned_face = cv2.resize(face_img, target_size)
                    
        return faces
    
    @staticmethod
    def align_face(image: np.ndarray,
                   landmarks: np.ndarray,
                   target_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
        """
        Align face using 5-point landmarks
        
        Args:
            image: Input image
            landmarks: 5-point facial landmarks
            target_size: Output size
            
        Returns:
            Aligned face image
        """
        # Reference 5-point landmarks for aligned face
        reference_pts = np.array([
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041]
        ], dtype=np.float32)
        
        # Scale reference points to target size
        scale_x = target_size[0] / 112.0
        scale_y = target_size[1] / 112.0
        reference_pts[:, 0] *= scale_x
        reference_pts[:, 1] *= scale_y
        
        # Estimate affine transform
        tfm = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32),
            reference_pts,
            method=cv2.LMEDS
        )[0]
        
        # Apply transformation
        aligned = cv2.warpAffine(
            image, tfm, target_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        
        return aligned
    
    def draw_faces(self, image: np.ndarray,
                   faces: List[Face],
                   draw_landmarks: bool = True) -> np.ndarray:
        """
        Draw detection results on image
        
        Args:
            image: Input image
            faces: List of detected faces
            draw_landmarks: Whether to draw landmarks
            
        Returns:
            Image with drawn faces
        """
        output = image.copy()
        
        for face in faces:
            # Draw bounding box
            x1, y1, x2, y2 = face.bbox.astype(int)
            color = (0, 255, 0) if face.confidence > 0.9 else (0, 255, 255)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw confidence
            label = f"{face.confidence:.2f}"
            if face.track_id is not None:
                label = f"ID:{face.track_id} {label}"
                
            cv2.putText(output, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw landmarks
            if draw_landmarks and face.landmarks is not None:
                for (x, y) in face.landmarks.astype(int):
                    cv2.circle(output, (x, y), 2, (0, 0, 255), -1)
                    
        return output

class FaceAligner:
    """
    Advanced face alignment with multiple methods
    """
    
    def __init__(self, method: str = "similarity"):
        self.method = method
        
    def align(self, image: np.ndarray,
              landmarks: np.ndarray,
              target_size: Tuple[int, int] = (112, 112),
              padding: float = 0.1) -> np.ndarray:
        """
        Align face with padding
        
        Args:
            image: Input image
            landmarks: Facial landmarks
            target_size: Output size
            padding: Padding ratio around face
            
        Returns:
            Aligned face image
        """
        if self.method == "similarity":
            return self._similarity_transform(image, landmarks, target_size, padding)
        elif self.method == "affine":
            return FaceDetector.align_face(image, landmarks, target_size)
        else:
            raise ValueError(f"Unknown alignment method: {self.method}")
    
    def _similarity_transform(self, image: np.ndarray,
                            landmarks: np.ndarray,
                            target_size: Tuple[int, int],
                            padding: float) -> np.ndarray:
        """
        Align using similarity transform with padding
        """
        # Get face center and size
        center = np.mean(landmarks, axis=0)
        face_size = np.max(landmarks, axis=0) - np.min(landmarks, axis=0)
        
        # Add padding
        scale = (1 + padding) * max(face_size) / min(target_size)
        
        # Build transformation matrix
        M = cv2.getRotationMatrix2D(tuple(center), 0, 1.0 / scale)
        M[0, 2] += target_size[0] / 2 - center[0]
        M[1, 2] += target_size[1] / 2 - center[1]
        
        # Apply transformation
        aligned = cv2.warpAffine(image, M, target_size,
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
        
        return aligned