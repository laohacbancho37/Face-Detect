"""
WebSocket endpoint for live streaming
"""
from fastapi import WebSocket, WebSocketDisconnect
from typing import Set
import asyncio
import json
import cv2
import base64
import numpy as np
from loguru import logger
from datetime import datetime

# Store active connections
active_connections: Set[WebSocket] = set()

async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for live face recognition
    """
    await websocket.accept()
    active_connections.add(websocket)
    
    try:
        logger.info(f"New WebSocket connection: {websocket.client}")
        
        # Import services
        from ..main import face_service, video_stream
        
        if not face_service or not video_stream:
            await websocket.send_json({
                "type": "error",
                "message": "Services not available"
            })
            return
        
        # Start streaming
        frame_count = 0
        
        while True:
            try:
                # Get frame from video stream
                frame = await video_stream.get_frame()
                
                if frame is None:
                    await asyncio.sleep(0.1)
                    continue
                
                frame_count += 1
                
                # Process every nth frame to reduce load
                if frame_count % 2 == 0:
                    # Process frame
                    result = await face_service.process_live_frame(frame)
                    
                    # Encode frame as base64 JPEG
                    _, buffer = cv2.imencode('.jpg', result["frame"], 
                                            [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    # Send to client
                    message = {
                        "type": "frame",
                        "data": {
                            "image": f"data:image/jpeg;base64,{frame_base64}",
                            "faces": result.get("faces", []),
                            "timestamp": datetime.now().isoformat(),
                            "frame_number": frame_count
                        }
                    }
                    
                    await websocket.send_json(message)
                
                # Small delay to control frame rate
                await asyncio.sleep(0.033)  # ~30 FPS max
                
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
                await asyncio.sleep(0.1)
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {websocket.client}")
        
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        
    finally:
        active_connections.discard(websocket)

async def broadcast_message(message: dict):
    """
    Broadcast message to all connected clients
    """
    disconnected = set()
    
    for connection in active_connections:
        try:
            await connection.send_json(message)
        except:
            disconnected.add(connection)
    
    # Remove disconnected clients
    for conn in disconnected:
        active_connections.discard(conn)