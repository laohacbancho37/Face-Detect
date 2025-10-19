"""
Multi-face tracking module using SORT algorithm
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from loguru import logger

class KalmanTracker:
    """
    Kalman filter for tracking bounding boxes
    """
    
    def __init__(self, bbox: np.ndarray):
        """
        Initialize tracker with initial bounding box
        
        Args:
            bbox: Initial bbox [x1, y1, x2, y2]
        """
        # Convert to center format [cx, cy, w, h]
        self.x = self._bbox_to_center(bbox)
        
        # State vector [cx, cy, w, h, vx, vy, vw, vh]
        self.state = np.zeros(8)
        self.state[:4] = self.x
        
        # Covariance matrix
        self.P = np.eye(8) * 1000
        self.P[4:, 4:] *= 0.01
        
        # Process noise
        self.Q = np.eye(8)
        self.Q[4:, 4:] *= 0.01
        
        # Measurement noise
        self.R = np.eye(4)
        
        # State transition matrix
        self.F = np.eye(8)
        dt = 1
        self.F[0, 4] = dt
        self.F[1, 5] = dt
        self.F[2, 6] = dt
        self.F[3, 7] = dt
        
        # Measurement matrix
        self.H = np.eye(4, 8)
        
        # Tracking info
        self.id = None
        self.hits = 1
        self.misses = 0
        self.age = 1
        
    def predict(self):
        """Predict next state"""
        # Predict state
        self.state = self.F @ self.state
        
        # Predict covariance
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Increment age and misses
        self.age += 1
        self.misses += 1
        
        return self._center_to_bbox(self.state[:4])
    
    def update(self, bbox: np.ndarray):
        """
        Update with new measurement
        
        Args:
            bbox: Detected bbox [x1, y1, x2, y2]
        """
        # Convert to center format
        z = self._bbox_to_center(bbox)
        
        # Innovation
        y = z - self.H @ self.state
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        self.state = self.state + K @ y
        
        # Update covariance
        I = np.eye(8)
        self.P = (I - K @ self.H) @ self.P
        
        # Update tracking info
        self.hits += 1
        self.misses = 0
    
    def get_state(self) -> np.ndarray:
        """Get current bbox state"""
        return self._center_to_bbox(self.state[:4])
    
    @staticmethod
    def _bbox_to_center(bbox: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [cx, cy, w, h]"""
        return np.array([
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2,
            bbox[2] - bbox[0],
            bbox[3] - bbox[1]
        ])
    
    @staticmethod
    def _center_to_bbox(center: np.ndarray) -> np.ndarray:
        """Convert [cx, cy, w, h] to [x1, y1, x2, y2]"""
        return np.array([
            center[0] - center[2] / 2,
            center[1] - center[3] / 2,
            center[0] + center[2] / 2,
            center[1] + center[3] / 2
        ])

class FaceTracker:
    """
    Multi-face tracker using SORT algorithm
    """
    
    def __init__(self, 
                 max_age: int = 30,
                 min_hits: int = 3,
                 iou_threshold: float = 0.3):
        """
        Initialize tracker
        
        Args:
            max_age: Maximum frames to keep tracker without detection
            min_hits: Minimum hits before reporting track
            iou_threshold: IOU threshold for matching
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.trackers: List[KalmanTracker] = []
        self.next_id = 1
        self.frame_count = 0
        
        # Track history for smoothing
        self.track_history: Dict[int, List[np.ndarray]] = defaultdict(list)
        self.history_size = 5
        
    def update(self, detections: List[np.ndarray]) -> List[Tuple[np.ndarray, int]]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detected bboxes [x1, y1, x2, y2]
            
        Returns:
            List of (bbox, track_id) tuples
        """
        self.frame_count += 1
        
        # Predict new locations
        for tracker in self.trackers:
            tracker.predict()
        
        # Match detections to trackers
        matched, unmatched_dets, unmatched_trks = self._match_detections(
            detections, self.trackers
        )
        
        # Update matched trackers
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(detections[det_idx])
        
        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            tracker = KalmanTracker(detections[det_idx])
            tracker.id = self.next_id
            self.next_id += 1
            self.trackers.append(tracker)
        
        # Remove old trackers
        self.trackers = [t for t in self.trackers if t.misses < self.max_age]
        
        # Get results
        results = []
        for tracker in self.trackers:
            if tracker.hits >= self.min_hits or self.frame_count <= self.min_hits:
                bbox = tracker.get_state()
                
                # Add to history for smoothing
                self.track_history[tracker.id].append(bbox)
                if len(self.track_history[tracker.id]) > self.history_size:
                    self.track_history[tracker.id].pop(0)
                
                # Smooth bbox using history
                if len(self.track_history[tracker.id]) > 1:
                    bbox = np.mean(self.track_history[tracker.id], axis=0)
                
                results.append((bbox, tracker.id))
        
        # Clean up old history
        active_ids = {t.id for t in self.trackers}
        self.track_history = {
            k: v for k, v in self.track_history.items() 
            if k in active_ids
        }
        
        return results
    
    def _match_detections(self, 
                         detections: List[np.ndarray],
                         trackers: List[KalmanTracker]) -> Tuple:
        """
        Match detections to existing trackers using IOU
        
        Returns:
            matched, unmatched_detections, unmatched_trackers
        """
        if len(trackers) == 0:
            return [], list(range(len(detections))), []
        
        if len(detections) == 0:
            return [], [], list(range(len(trackers)))
        
        # Compute IOU matrix
        iou_matrix = np.zeros((len(detections), len(trackers)))
        
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                trk_bbox = trk.get_state()
                iou_matrix[d, t] = self._compute_iou(det, trk_bbox)
        
        # Hungarian algorithm for optimal matching
        matched_indices = []
        
        if min(iou_matrix.shape) > 0:
            # Use cost matrix (1 - IOU)
            cost_matrix = 1 - iou_matrix
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            for r, c in zip(row_ind, col_ind):
                if iou_matrix[r, c] >= self.iou_threshold:
                    matched_indices.append([r, c])
        
        matched_indices = np.array(matched_indices)
        
        # Get unmatched detections and trackers
        unmatched_dets = []
        unmatched_trks = []
        
        for d in range(len(detections)):
            if len(matched_indices) == 0 or d not in matched_indices[:, 0]:
                unmatched_dets.append(d)
                
        for t in range(len(trackers)):
            if len(matched_indices) == 0 or t not in matched_indices[:, 1]:
                unmatched_trks.append(t)
        
        return matched_indices, unmatched_dets, unmatched_trks
    
    @staticmethod
    def _compute_iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """
        Compute IOU between two bboxes
        
        Args:
            bbox1, bbox2: Bboxes in format [x1, y1, x2, y2]
            
        Returns:
            IOU value
        """
        # Compute intersection
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Compute union
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def reset(self):
        """Reset tracker state"""
        self.trackers = []
        self.next_id = 1
        self.frame_count = 0
        self.track_history.clear()

class TrackingManager:
    """
    Manage tracking with identity association
    """
    
    def __init__(self):
        self.tracker = FaceTracker()
        self.track_identities: Dict[int, Optional[str]] = {}
        self.identity_confidence: Dict[int, float] = {}
        self.identity_history: Dict[int, List[str]] = defaultdict(list)
        
    def update(self, 
               detections: List[np.ndarray],
               identities: List[Optional[Dict]]) -> List[Dict]:
        """
        Update tracking with identity information
        
        Args:
            detections: List of detected bboxes
            identities: List of identity results from recognition
            
        Returns:
            List of tracking results with identities
        """
        # Update tracker
        tracked = self.tracker.update(detections)
        
        # Associate identities with tracks
        results = []
        
        for bbox, track_id in tracked:
            # Find matching detection
            best_match_idx = None
            best_iou = 0
            
            for i, det in enumerate(detections):
                iou = self.tracker._compute_iou(bbox, det)
                if iou > best_iou:
                    best_iou = iou
                    best_match_idx = i
            
            # Get identity for this track
            identity = None
            confidence = 0.0
            
            if best_match_idx is not None and identities[best_match_idx]:
                identity_result = identities[best_match_idx]
                
                # Update identity history
                if identity_result:
                    self.identity_history[track_id].append(identity_result["user_id"])
                    
                    # Keep only recent history
                    if len(self.identity_history[track_id]) > 10:
                        self.identity_history[track_id].pop(0)
                    
                    # Get most common identity
                    from collections import Counter
                    identity_counts = Counter(self.identity_history[track_id])
                    most_common = identity_counts.most_common(1)[0]
                    
                    if most_common[1] >= 3:  # Require at least 3 consistent identifications
                        self.track_identities[track_id] = most_common[0]
                        self.identity_confidence[track_id] = identity_result["confidence"]
            
            # Get stored identity
            if track_id in self.track_identities:
                identity = self.track_identities[track_id]
                confidence = self.identity_confidence.get(track_id, 0.0)
            
            result = {
                "bbox": bbox.tolist(),
                "track_id": track_id,
                "identity": identity,
                "confidence": confidence
            }
            
            results.append(result)
        
        # Clean up old tracks
        active_ids = {r["track_id"] for r in results}
        self.track_identities = {
            k: v for k, v in self.track_identities.items() 
            if k in active_ids
        }
        self.identity_confidence = {
            k: v for k, v in self.identity_confidence.items() 
            if k in active_ids
        }
        self.identity_history = {
            k: v for k, v in self.identity_history.items() 
            if k in active_ids
        }
        
        return results