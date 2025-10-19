"""
Video stream handler for RTSP/ONVIF cameras
Integrates with go2rtc for optimal performance
"""
import cv2
import av
import numpy as np
import asyncio
import threading
import queue
from typing import Optional, Generator, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
import time
from loguru import logger
from ..config import settings

@dataclass
class StreamConfig:
    """Configuration for video stream"""
    rtsp_url: str
    use_go2rtc: bool = True
    buffer_size: int = 10
    target_fps: int = 15
    frame_skip: int = 2
    reconnect_attempts: int = 3
    reconnect_delay: int = 5
    timeout: int = 30

class VideoStreamHandler:
    """
    Handles RTSP video stream with buffering and error recovery
    Supports both direct RTSP and go2rtc proxy
    """
    
    def __init__(self, config: StreamConfig):
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self.container: Optional[av.container.InputContainer] = None
        self.frame_buffer = queue.Queue(maxsize=config.buffer_size)
        self.is_running = False
        self.last_frame: Optional[np.ndarray] = None
        self.fps_counter = FPSCounter()
        self.capture_thread: Optional[threading.Thread] = None
        self.use_pyav = False  # Flag to switch between cv2 and PyAV
        
    def connect(self) -> bool:
        """Establish connection to video stream"""
        for attempt in range(self.config.reconnect_attempts):
            try:
                if self.config.use_go2rtc:
                    # Try go2rtc WebRTC endpoint first
                    stream_url = self._get_go2rtc_url()
                else:
                    stream_url = self.config.rtsp_url
                
                logger.info(f"Attempting connection to: {stream_url} (attempt {attempt + 1})")
                
                # Try OpenCV first
                if self._connect_opencv(stream_url):
                    self.use_pyav = False
                    logger.success("Connected via OpenCV")
                    return True
                    
                # Fallback to PyAV for better RTSP support
                if self._connect_pyav(stream_url):
                    self.use_pyav = True
                    logger.success("Connected via PyAV")
                    return True
                    
            except Exception as e:
                logger.error(f"Connection attempt {attempt + 1} failed: {e}")
                
            if attempt < self.config.reconnect_attempts - 1:
                time.sleep(self.config.reconnect_delay)
                
        return False
    
    def _connect_opencv(self, url: str) -> bool:
        """Connect using OpenCV"""
        try:
            self.cap = cv2.VideoCapture(url)
            
            # Set capture properties for better performance
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
            
            # Test read
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.last_frame = frame
                return True
                
            self.cap.release()
            self.cap = None
            return False
            
        except Exception as e:
            logger.error(f"OpenCV connection failed: {e}")
            return False
    
    def _connect_pyav(self, url: str) -> bool:
        """Connect using PyAV for better RTSP support"""
        try:
            options = {
                'rtsp_transport': 'tcp',
                'stimeout': str(self.config.timeout * 1000000),  # microseconds
                'max_delay': '5000000',
                'fflags': 'nobuffer',
                'flags': 'low_delay'
            }
            
            self.container = av.open(url, options=options)
            self.video_stream = self.container.streams.video[0]
            
            # Test read
            for packet in self.container.demux(self.video_stream):
                for frame in packet.decode():
                    img = frame.to_ndarray(format='bgr24')
                    self.last_frame = img
                    return True
                    
            return False
            
        except Exception as e:
            logger.error(f"PyAV connection failed: {e}")
            return False
    
    def _get_go2rtc_url(self) -> str:
        """Get stream URL from go2rtc"""
        # go2rtc provides different endpoints
        # For WebRTC: ws://localhost:1984/api/ws
        # For RTSP proxy: rtsp://localhost:8554/camera_name
        # For HTTP MJPEG: http://localhost:1984/api/stream.mjpeg?src=camera_name
        
        # Use HTTP MJPEG for simplicity
        camera_name = "camera1"  # Configure this in go2rtc.yaml
        return f"{settings.go2rtc_url}/api/stream.mjpeg?src={camera_name}"
    
    def start(self):
        """Start capture thread"""
        if not self.is_running:
            self.is_running = True
            self.capture_thread = threading.Thread(target=self._capture_loop)
            self.capture_thread.daemon = True
            self.capture_thread.start()
            logger.info("Video capture thread started")
    
    def stop(self):
        """Stop capture thread"""
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=5)
        self._release()
        logger.info("Video capture stopped")
    
    def _capture_loop(self):
        """Main capture loop running in separate thread"""
        frame_count = 0
        
        while self.is_running:
            try:
                frame = None
                
                if self.use_pyav and self.container:
                    frame = self._read_pyav_frame()
                elif self.cap:
                    frame = self._read_opencv_frame()
                
                if frame is not None:
                    frame_count += 1
                    
                    # Apply frame skip
                    if frame_count % self.config.frame_skip == 0:
                        # Add to buffer
                        if self.frame_buffer.full():
                            try:
                                self.frame_buffer.get_nowait()
                            except queue.Empty:
                                pass
                        
                        self.frame_buffer.put(frame)
                        self.last_frame = frame
                        self.fps_counter.tick()
                        
                else:
                    # Reconnect on failure
                    logger.warning("Frame read failed, attempting reconnection")
                    self._reconnect()
                    
            except Exception as e:
                logger.error(f"Capture loop error: {e}")
                time.sleep(0.1)
    
    def _read_opencv_frame(self) -> Optional[np.ndarray]:
        """Read frame using OpenCV"""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None
    
    def _read_pyav_frame(self) -> Optional[np.ndarray]:
        """Read frame using PyAV"""
        try:
            for packet in self.container.demux(self.video_stream):
                for frame in packet.decode():
                    return frame.to_ndarray(format='bgr24')
        except Exception as e:
            logger.error(f"PyAV read error: {e}")
        return None
    
    def _reconnect(self):
        """Attempt to reconnect to stream"""
        logger.info("Attempting reconnection...")
        self._release()
        time.sleep(self.config.reconnect_delay)
        self.connect()
    
    def _release(self):
        """Release video resources"""
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.container:
            self.container.close()
            self.container = None
    
    def get_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Get latest frame from buffer"""
        try:
            frame = self.frame_buffer.get(timeout=timeout)
            return frame
        except queue.Empty:
            return self.last_frame
    
    def get_fps(self) -> float:
        """Get current FPS"""
        return self.fps_counter.get_fps()
    
    @property
    def is_connected(self) -> bool:
        """Check if stream is connected"""
        if self.use_pyav:
            return self.container is not None
        return self.cap is not None and self.cap.isOpened()

class FPSCounter:
    """Helper class to calculate FPS"""
    
    def __init__(self, window_size: int = 30):
        self.timestamps = []
        self.window_size = window_size
        
    def tick(self):
        """Record frame timestamp"""
        now = time.time()
        self.timestamps.append(now)
        
        # Keep only recent timestamps
        if len(self.timestamps) > self.window_size:
            self.timestamps = self.timestamps[-self.window_size:]
    
    def get_fps(self) -> float:
        """Calculate current FPS"""
        if len(self.timestamps) < 2:
            return 0.0
            
        time_span = self.timestamps[-1] - self.timestamps[0]
        if time_span > 0:
            return (len(self.timestamps) - 1) / time_span
        return 0.0

# Async wrapper for integration with FastAPI
class AsyncVideoStream:
    """Async wrapper for video stream"""
    
    def __init__(self, config: StreamConfig):
        self.stream = VideoStreamHandler(config)
        self.executor = None
        
    async def start(self):
        """Start stream asynchronously"""
        loop = asyncio.get_event_loop()
        self.executor = loop.run_in_executor(None, self.stream.connect)
        connected = await self.executor
        
        if connected:
            self.stream.start()
            return True
        return False
    
    async def get_frame(self) -> Optional[np.ndarray]:
        """Get frame asynchronously"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.stream.get_frame)
    
    async def stop(self):
        """Stop stream asynchronously"""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.stream.stop)