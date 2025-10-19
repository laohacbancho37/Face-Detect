"""
Face Recognition Service - Main business logic
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import shutil
from datetime import datetime
import asyncio
from loguru import logger

from ..models.face_detector import FaceDetector
from ..models.face_embedder import FaceEmbedder, FaceMatcher, FaceProfile
from ..models.face_tracker import TrackingManager
from ..config import settings

class FaceRecognitionService:
    """
    Main service for face recognition operations
    """
    
    def __init__(self):
        self.detector = None
        self.embedder = None
        self.matcher = None
        self.tracker = TrackingManager()
        self.initialized = False
        
    async def initialize(self):
        """Initialize all components"""
        try:
            logger.info("Initializing face recognition service...")
            
            # Initialize in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            
            # Initialize detector
            self.detector = await loop.run_in_executor(
                None, FaceDetector, "buffalo_l", "cpu"
            )
            
            # Initialize embedder
            self.embedder = await loop.run_in_executor(
                None, FaceEmbedder, "buffalo_l", "cpu"
            )
            
            # Initialize matcher
            self.matcher = FaceMatcher(threshold=settings.recognition_threshold)
            
            self.initialized = True
            logger.success("Face recognition service initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize service: {e}")
            raise
    
    async def register_face(self, 
                           user_id: str,
                           name: str,
                           image: np.ndarray,
                           metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Register a new face profile
        
        Args:
            user_id: Unique user identifier
            name: Person's name
            image: Face image
            metadata: Additional metadata
            
        Returns:
            Registration result
        """
        try:
            if not self.initialized:
                await self.initialize()
            
            # Detect and align faces
            faces = self.detector.detect_and_align(image)
            
            if len(faces) == 0:
                return {
                    "success": False,
                    "error": "No face detected in image"
                }
            
            if len(faces) > 1:
                return {
                    "success": False,
                    "error": f"Multiple faces detected ({len(faces)}). Please provide image with single face."
                }
            
            face = faces[0]
            
            if face.aligned_face is None:
                return {
                    "success": False,
                    "error": "Failed to align face"
                }
            
            # Extract embedding
            embedding = self.embedder.extract_embedding(face.aligned_face)
            
            # Create profile directory
            user_dir = settings.storage_path / user_id
            user_dir.mkdir(parents=True, exist_ok=True)
            
            # Save original image
            image_dir = user_dir / "images"
            image_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = image_dir / f"{timestamp}.jpg"
            cv2.imwrite(str(image_path), image)
            
            # Save aligned face
            aligned_path = image_dir / f"{timestamp}_aligned.jpg"
            cv2.imwrite(str(aligned_path), face.aligned_face)
            
            # Create or update profile
            profile_file = user_dir / "profile.json"
            
            if profile_file.exists():
                # Load existing profile
                with open(profile_file, 'r') as f:
                    profile_data = json.load(f)
                    
                # Load existing embeddings
                embedding_file = user_dir / "embeddings.npy"
                if embedding_file.exists():
                    embeddings = np.load(embedding_file)
                    if len(embeddings.shape) == 1:
                        embeddings = [embeddings]
                    embeddings = list(embeddings)
                else:
                    embeddings = []
                    
                # Add new embedding
                embeddings.append(embedding)
                
                # Update profile
                profile_data["updated_at"] = datetime.now().isoformat()
                profile_data["face_count"] = len(embeddings)
                
            else:
                # Create new profile
                profile_data = {
                    "user_id": user_id,
                    "name": name,
                    "metadata": metadata or {},
                    "created_at": datetime.now().isoformat(),
                    "updated_at": datetime.now().isoformat(),
                    "face_count": 1
                }
                embeddings = [embedding]
            
            # Save profile
            with open(profile_file, 'w') as f:
                json.dump(profile_data, f, indent=2)
            
            # Save embeddings
            embedding_file = user_dir / "embeddings.npy"
            np.save(embedding_file, np.array(embeddings))
            
            # Create FaceProfile object
            profile = FaceProfile(
                user_id=user_id,
                name=name,
                embeddings=embeddings,
                metadata=metadata or {},
                created_at=profile_data["created_at"],
                updated_at=profile_data["updated_at"]
            )
            
            # Add to matcher
            self.matcher.add_profile(profile)
            
            logger.info(f"Registered face for {name} (ID: {user_id})")
            
            return {
                "success": True,
                "user_id": user_id,
                "face_count": len(embeddings)
            }
            
        except Exception as e:
            logger.error(f"Registration error: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def recognize_faces(self,
                             image: np.ndarray,
                             threshold: Optional[float] = None) -> List[Dict]:
        """
        Recognize faces in image
        
        Args:
            image: Input image
            threshold: Optional recognition threshold
            
        Returns:
            List of recognition results
        """
        try:
            if not self.initialized:
                await self.initialize()
            
            if threshold:
                self.matcher.threshold = threshold
            
            # Detect and align faces
            faces = self.detector.detect_and_align(image)
            
            results = []
            detections = []
            identities = []
            
            for face in faces:
                detection = face.bbox
                detections.append(detection)
                
                identity = None
                
                if face.aligned_face is not None:
                    # Extract embedding
                    embedding = self.embedder.extract_embedding(face.aligned_face)
                    
                    # Match against profiles
                    match_result = self.matcher.match_detailed(embedding)
                    
                    if match_result:
                        identity = match_result
                
                identities.append(identity)
            
            # Update tracker
            tracked_results = self.tracker.update(detections, identities)
            
            # Format results
            for tracked in tracked_results:
                result = {
                    "bbox": tracked["bbox"],
                    "track_id": tracked["track_id"],
                    "confidence": tracked.get("confidence", 0.0),
                    "identity": None
                }
                
                if tracked.get("identity"):
                    # Get profile info
                    profile = self.matcher.profiles.get(tracked["identity"])
                    if profile:
                        result["identity"] = {
                            "user_id": profile.user_id,
                            "name": profile.name,
                            "confidence": tracked["confidence"]
                        }
                
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Recognition error: {e}")
            return []
    
    async def list_profiles(self) -> List[Dict]:
        """List all registered profiles"""
        try:
            profiles = []
            
            storage_path = settings.storage_path
            if not storage_path.exists():
                return profiles
            
            for user_dir in storage_path.iterdir():
                if user_dir.is_dir():
                    profile_file = user_dir / "profile.json"
                    
                    if profile_file.exists():
                        with open(profile_file, 'r') as f:
                            profile_data = json.load(f)
                            profiles.append(profile_data)
            
            return profiles
            
        except Exception as e:
            logger.error(f"List profiles error: {e}")
            return []
    
    async def get_profile(self, user_id: str) -> Optional[Dict]:
        """Get specific profile"""
        try:
            profile_file = settings.storage_path / user_id / "profile.json"
            
            if profile_file.exists():
                with open(profile_file, 'r') as f:
                    return json.load(f)
            
            return None
            
        except Exception as e:
            logger.error(f"Get profile error: {e}")
            return None
    
    async def delete_profile(self, user_id: str) -> bool:
        """Delete a profile"""
        try:
            user_dir = settings.storage_path / user_id
            
            if user_dir.exists():
                # Remove from matcher
                self.matcher.remove_profile(user_id)
                
                # Delete directory
                shutil.rmtree(user_dir)
                
                logger.info(f"Deleted profile: {user_id}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Delete profile error: {e}")
            return False
    
    async def add_face_to_profile(self,
                                 user_id: str,
                                 image: np.ndarray) -> Dict[str, Any]:
        """Add additional face to existing profile"""
        try:
            profile = await self.get_profile(user_id)
            
            if not profile:
                return {
                    "success": False,
                    "error": f"Profile {user_id} not found"
                }
            
            # Use register_face with existing profile
            result = await self.register_face(
                user_id=user_id,
                name=profile["name"],
                image=image,
                metadata=profile.get("metadata", {})
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Add face error: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            # Reset tracker
            self.tracker.tracker.reset()
            
            logger.info("Service cleanup completed")
            
        except Exception as e:
            logger.error(f"Cleanup error: {e}")

    async def process_live_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Process single frame for live recognition
        
        Args:
            frame: Video frame
            
        Returns:
            Processing result with faces and metadata
        """
        try:
            # Recognize faces
            faces = await self.recognize_faces(frame)
            
            # Draw annotations
            annotated_frame = self.draw_annotations(frame, faces)
            
            return {
                "success": True,
                "faces": faces,
                "frame": annotated_frame,
                "timestamp": datetime.now().isoformat(),
                "fps": self.tracker.tracker.frame_count
            }
            
        except Exception as e:
            logger.error(f"Process frame error: {e}")
            return {
                "success": False,
                "error": str(e),
                "frame": frame
            }
    
    def draw_annotations(self, 
                        frame: np.ndarray,
                        faces: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input frame
            faces: List of face detection results
            
        Returns:
            Annotated frame
        """
        output = frame.copy()
        
        for face in faces:
            bbox = face["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            
            # Choose color based on recognition
            if face.get("identity"):
                color = (0, 255, 0)  # Green for recognized
                label = face["identity"]["name"]
                confidence = face["identity"]["confidence"]
                label = f"{label} ({confidence:.2f})"
            else:
                color = (0, 0, 255)  # Red for unknown
                label = "Unknown"
            
            # Add track ID if available
            if face.get("track_id"):
                label = f"[{face['track_id']}] {label}"
            
            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, 
                         (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1),
                         color, -1)
            
            # Draw label text
            cv2.putText(output, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add FPS counter
        fps_text = f"FPS: {self.tracker.tracker.frame_count}"
        cv2.putText(output, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return output