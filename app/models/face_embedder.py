"""
Face Embedding Extraction and Matching Module
Uses InsightFace ArcFace for robust face recognition
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import insightface
from insightface.model_zoo import get_model
import onnxruntime as ort
from scipy.spatial.distance import cosine
from sklearn.preprocessing import normalize
from pathlib import Path
import pickle
import json
from loguru import logger
from ..config import settings, MODEL_CONFIGS

@dataclass
class FaceProfile:
    """Face profile for recognition"""
    user_id: str
    name: str
    embeddings: List[np.ndarray]  # Multiple embeddings per person
    metadata: Dict[str, Any]
    created_at: str
    updated_at: str

class FaceEmbedder:
    """
    Extract face embeddings using ArcFace
    """
    
    def __init__(self, model_name: str = "buffalo_l", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.model_path = settings.model_path / model_name
        self.config = MODEL_CONFIGS["recognizer"]
        
        # Initialize recognition model
        self._initialize_model()
        
    def _initialize_model(self):
        """Initialize ArcFace model"""
        try:
            # Create model directory if not exists
            self.model_path.mkdir(parents=True, exist_ok=True)
            
            # Load recognition model
            model_file = self.model_path / self.config["model_file"]
            
            if not model_file.exists():
                logger.warning(f"Model file not found: {model_file}")
                self._download_model()
                
            # Initialize ONNX Runtime session
            providers = ['CUDAExecutionProvider'] if self.device == 'cuda' else ['CPUExecutionProvider']
            self.session = ort.InferenceSession(str(model_file), providers=providers)
            
            # Get input/output details
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            logger.success(f"Face embedder initialized: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize face embedder: {e}")
            raise
    
    def _download_model(self):
        """Download InsightFace model"""
        try:
            from insightface.model_zoo import get_model
            
            # Download buffalo_l model
            model = get_model('buffalo_l', root=str(settings.model_path))
            logger.success("Model downloaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise
    
    def extract_embedding(self, face_image: np.ndarray,
                         normalize_embedding: bool = True) -> np.ndarray:
        """
        Extract embedding from aligned face image
        
        Args:
            face_image: Aligned face image (112x112)
            normalize_embedding: Whether to L2 normalize
            
        Returns:
            Face embedding vector (512-dim)
        """
        try:
            # Preprocess image
            input_image = self._preprocess_image(face_image)
            
            # Run inference
            embedding = self.session.run(
                [self.output_name],
                {self.input_name: input_image}
            )[0]
            
            # Flatten and normalize
            embedding = embedding.flatten()
            
            if normalize_embedding:
                embedding = embedding / np.linalg.norm(embedding)
                
            return embedding
            
        except Exception as e:
            logger.error(f"Embedding extraction error: {e}")
            return np.zeros(self.config["embedding_dim"])
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model input
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Preprocessed image tensor
        """
        # Resize if needed
        if image.shape[:2] != self.config["input_size"]:
            image = cv2.resize(image, self.config["input_size"])
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize to [-1, 1]
        image = (image.astype(np.float32) - 127.5) / 127.5
        
        # Add batch dimension and transpose to NCHW
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def extract_multiple(self, face_images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Extract embeddings for multiple faces
        
        Args:
            face_images: List of aligned face images
            
        Returns:
            List of embeddings
        """
        embeddings = []
        
        for face_image in face_images:
            embedding = self.extract_embedding(face_image)
            embeddings.append(embedding)
            
        return embeddings

class FaceMatcher:
    """
    Match faces against registered profiles
    """
    
    def __init__(self, threshold: float = 0.45, method: str = "cosine"):
        self.threshold = threshold
        self.method = method
        self.profiles: Dict[str, FaceProfile] = {}
        self.profile_embeddings: Dict[str, np.ndarray] = {}
        
        # Load existing profiles
        self.load_profiles()
        
    def load_profiles(self):
        """Load all registered face profiles"""
        try:
            storage_path = settings.storage_path
            
            if not storage_path.exists():
                storage_path.mkdir(parents=True, exist_ok=True)
                return
                
            # Load each profile
            for user_dir in storage_path.iterdir():
                if user_dir.is_dir():
                    profile_file = user_dir / "profile.json"
                    embedding_file = user_dir / "embeddings.npy"
                    
                    if profile_file.exists() and embedding_file.exists():
                        # Load profile metadata
                        with open(profile_file, 'r') as f:
                            metadata = json.load(f)
                            
                        # Load embeddings
                        embeddings = np.load(embedding_file)
                        if len(embeddings.shape) == 1:
                            embeddings = [embeddings]
                        else:
                            embeddings = list(embeddings)
                            
                        profile = FaceProfile(
                            user_id=metadata["user_id"],
                            name=metadata["name"],
                            embeddings=embeddings,
                            metadata=metadata.get("metadata", {}),
                            created_at=metadata.get("created_at", ""),
                            updated_at=metadata.get("updated_at", "")
                        )
                        
                        self.profiles[profile.user_id] = profile
                        
                        # Compute average embedding for fast matching
                        avg_embedding = np.mean(embeddings, axis=0)
                        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                        self.profile_embeddings[profile.user_id] = avg_embedding
                        
            logger.info(f"Loaded {len(self.profiles)} face profiles")
            
        except Exception as e:
            logger.error(f"Failed to load profiles: {e}")
    
    def match(self, embedding: np.ndarray,
              top_k: int = 1) -> List[Tuple[str, float]]:
        """
        Match embedding against registered profiles
        
        Args:
            embedding: Face embedding to match
            top_k: Number of top matches to return
            
        Returns:
            List of (user_id, similarity) tuples
        """
        if len(self.profile_embeddings) == 0:
            return []
            
        matches = []
        
        # Normalize query embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        # Compute similarities
        for user_id, profile_embedding in self.profile_embeddings.items():
            similarity = self._compute_similarity(embedding, profile_embedding)
            
            if similarity >= self.threshold:
                matches.append((user_id, similarity))
                
        # Sort by similarity
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches[:top_k]
    
    def match_detailed(self, embedding: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Get detailed match result with profile information
        
        Args:
            embedding: Face embedding to match
            
        Returns:
            Match result with profile details or None
        """
        matches = self.match(embedding, top_k=1)
        
        if matches:
            user_id, similarity = matches[0]
            profile = self.profiles[user_id]
            
            return {
                "user_id": user_id,
                "name": profile.name,
                "confidence": float(similarity),
                "metadata": profile.metadata
            }
            
        return None
    
    def _compute_similarity(self, embedding1: np.ndarray,
                          embedding2: np.ndarray) -> float:
        """
        Compute similarity between two embeddings
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Similarity score [0, 1]
        """
        if self.method == "cosine":
            # Cosine similarity
            return float(np.dot(embedding1, embedding2))
        elif self.method == "euclidean":
            # Euclidean distance converted to similarity
            distance = np.linalg.norm(embedding1 - embedding2)
            return 1.0 / (1.0 + distance)
        else:
            raise ValueError(f"Unknown similarity method: {self.method}")
    
    def add_profile(self, profile: FaceProfile):
        """Add new profile to matcher"""
        self.profiles[profile.user_id] = profile
        
        # Compute average embedding
        avg_embedding = np.mean(profile.embeddings, axis=0)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        self.profile_embeddings[profile.user_id] = avg_embedding
        
        logger.info(f"Added profile: {profile.name} ({profile.user_id})")
    
    def remove_profile(self, user_id: str):
        """Remove profile from matcher"""
        if user_id in self.profiles:
            del self.profiles[user_id]
            del self.profile_embeddings[user_id]
            logger.info(f"Removed profile: {user_id}")
    
    def update_profile_embedding(self, user_id: str,
                                 new_embedding: np.ndarray):
        """
        Add new embedding to existing profile
        
        Args:
            user_id: User ID
            new_embedding: New face embedding
        """
        if user_id in self.profiles:
            profile = self.profiles[user_id]
            profile.embeddings.append(new_embedding)
            
            # Update average embedding
            avg_embedding = np.mean(profile.embeddings, axis=0)
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            self.profile_embeddings[user_id] = avg_embedding
            
            # Save to disk
            self._save_profile(profile)
            
            logger.info(f"Updated profile embedding: {user_id}")
    
    def _save_profile(self, profile: FaceProfile):
        """Save profile to disk"""
        try:
            user_dir = settings.storage_path / profile.user_id
            user_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metadata
            profile_file = user_dir / "profile.json"
            metadata = {
                "user_id": profile.user_id,
                "name": profile.name,
                "metadata": profile.metadata,
                "created_at": profile.created_at,
                "updated_at": profile.updated_at
            }
            
            with open(profile_file, 'w') as f:
                json.dump(metadata, f, indent=2)
                
            # Save embeddings
            embedding_file = user_dir / "embeddings.npy"
            np.save(embedding_file, np.array(profile.embeddings))
            
        except Exception as e:
            logger.error(f"Failed to save profile: {e}")

class FaceRecognitionPipeline:
    """
    Complete face recognition pipeline
    """
    
    def __init__(self):
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder()
        self.matcher = FaceMatcher()
        
    def recognize(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Recognize faces in image
        
        Args:
            image: Input image
            
        Returns:
            List of recognition results
        """
        results = []
        
        # Detect and align faces
        faces = self.detector.detect_and_align(image)
        
        for face in faces:
            if face.aligned_face is not None:
                # Extract embedding
                embedding = self.embedder.extract_embedding(face.aligned_face)
                
                # Match against profiles
                match_result = self.matcher.match_detailed(embedding)
                
                if match_result:
                    result = {
                        "bbox": face.bbox.tolist(),
                        "confidence": float(face.confidence),
                        "identity": match_result
                    }
                else:
                    result = {
                        "bbox": face.bbox.tolist(),
                        "confidence": float(face.confidence),
                        "identity": None
                    }
                    
                results.append(result)
                
        return results