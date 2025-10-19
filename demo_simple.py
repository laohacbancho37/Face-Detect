"""
Simplified Demo Version - Face Recognition System
For testing without heavy dependencies
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn
import numpy as np
import json
import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import asyncio
import random

# Create FastAPI app
app = FastAPI(title="Face Recognition Demo", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Mount static files
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# In-memory storage for demo
profiles_db = {}
face_embeddings = {}

# Mock face detection/recognition
class MockFaceService:
    """Mock service for demo purposes"""
    
    def detect_faces(self, image_data):
        """Simulate face detection"""
        # Return random face detection
        num_faces = random.randint(1, 3)
        faces = []
        
        for i in range(num_faces):
            face = {
                "bbox": [
                    random.randint(100, 300),
                    random.randint(100, 300),
                    random.randint(350, 500),
                    random.randint(350, 500)
                ],
                "confidence": random.uniform(0.85, 0.99),
                "track_id": i + 1
            }
            faces.append(face)
        
        return faces
    
    def extract_embedding(self, face_image):
        """Simulate embedding extraction"""
        # Return random 512-dim embedding
        return np.random.randn(512)
    
    def match_face(self, embedding, threshold=0.45):
        """Simulate face matching"""
        if len(face_embeddings) == 0:
            return None
            
        # Randomly match to existing profile for demo
        if random.random() > 0.5 and len(profiles_db) > 0:
            user_id = random.choice(list(profiles_db.keys()))
            return {
                "user_id": user_id,
                "name": profiles_db[user_id]["name"],
                "confidence": random.uniform(threshold, 0.95)
            }
        return None

face_service = MockFaceService()

@app.get("/")
async def root():
    """Serve main page"""
    try:
        with open("web/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except:
        return HTMLResponse(content="""
        <html>
        <body>
            <h1>Face Recognition System - Demo Mode</h1>
            <p>Web UI file not found. Use API endpoints:</p>
            <ul>
                <li>POST /api/register - Register face</li>
                <li>POST /api/recognize - Recognize face</li>
                <li>GET /api/profiles - List profiles</li>
                <li>GET /health - Health check</li>
            </ul>
            <p>API Docs: <a href="/docs">/docs</a></p>
        </body>
        </html>
        """)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "mode": "demo",
        "version": "1.0.0",
        "profiles_count": len(profiles_db),
        "message": "Running in simplified demo mode"
    }

@app.post("/api/register")
async def register_face(
    name: str = Form(...),
    user_id: Optional[str] = Form(None),
    metadata: Optional[str] = Form("{}")
):
    """Register a new face (demo mode)"""
    try:
        # Generate user_id if not provided
        if not user_id:
            user_id = f"user_{len(profiles_db) + 1:03d}"
        
        # Parse metadata
        try:
            metadata_dict = json.loads(metadata)
        except:
            metadata_dict = {}
        
        # Create profile
        profile = {
            "user_id": user_id,
            "name": name,
            "metadata": metadata_dict,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "face_count": 1
        }
        
        # Store profile
        profiles_db[user_id] = profile
        
        # Generate mock embedding
        face_embeddings[user_id] = face_service.extract_embedding(None)
        
        # Create storage directory
        user_dir = Path(f"storage_data/{user_id}")
        user_dir.mkdir(parents=True, exist_ok=True)
        
        # Save profile to file
        profile_file = user_dir / "profile.json"
        with open(profile_file, "w") as f:
            json.dump(profile, f, indent=2)
        
        return JSONResponse({
            "success": True,
            "user_id": user_id,
            "message": f"Successfully registered {name} (Demo Mode)",
            "face_count": 1
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/recognize")
async def recognize_faces():
    """Recognize faces (demo mode)"""
    try:
        # Simulate face detection
        faces = face_service.detect_faces(None)
        
        # Add identity to faces
        results = []
        for face in faces:
            # Try to match face
            identity = face_service.match_face(None)
            
            result = {
                "bbox": face["bbox"],
                "confidence": face["confidence"],
                "track_id": face.get("track_id"),
                "identity": identity
            }
            results.append(result)
        
        return JSONResponse({
            "success": True,
            "faces": results,
            "total_faces": len(results),
            "mode": "demo"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/profiles")
async def list_profiles():
    """List all profiles"""
    profiles = list(profiles_db.values())
    return JSONResponse(profiles)

@app.get("/api/profile/{user_id}")
async def get_profile(user_id: str):
    """Get specific profile"""
    if user_id not in profiles_db:
        raise HTTPException(status_code=404, detail="Profile not found")
    
    return JSONResponse(profiles_db[user_id])

@app.delete("/api/profile/{user_id}")
async def delete_profile(user_id: str):
    """Delete a profile"""
    if user_id not in profiles_db:
        raise HTTPException(status_code=404, detail="Profile not found")
    
    del profiles_db[user_id]
    if user_id in face_embeddings:
        del face_embeddings[user_id]
    
    return JSONResponse({
        "success": True,
        "message": f"Profile {user_id} deleted"
    })

@app.get("/api/live/snapshot")
async def get_live_snapshot():
    """Get mock snapshot"""
    # Create a simple test image
    import PIL.Image
    import PIL.ImageDraw
    
    # Create blank image
    img = PIL.Image.new('RGB', (640, 480), color='black')
    draw = PIL.ImageDraw.Draw(img)
    
    # Draw some text
    draw.text((200, 200), "Camera Feed (Demo Mode)", fill='white')
    draw.text((200, 250), f"Time: {datetime.now().strftime('%H:%M:%S')}", fill='white')
    
    # Draw mock faces
    faces = face_service.detect_faces(None)
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
        draw.text((x1, y1-20), f"Face {i+1}", fill='green')
    
    # Convert to bytes
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    
    return StreamingResponse(img_byte_arr, media_type="image/jpeg")

# WebSocket endpoint simulation
@app.websocket("/ws/live")
async def websocket_endpoint(websocket):
    """WebSocket for live feed (demo)"""
    await websocket.accept()
    
    try:
        while True:
            # Send mock frame data
            faces = face_service.detect_faces(None)
            
            # Add identities
            for face in faces:
                face["identity"] = face_service.match_face(None)
            
            message = {
                "type": "frame",
                "data": {
                    "faces": faces,
                    "timestamp": datetime.now().isoformat(),
                    "fps": random.randint(20, 30)
                }
            }
            
            await websocket.send_json(message)
            await asyncio.sleep(1)  # Send update every second
            
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        await websocket.close()

# Add demo data on startup
@app.on_event("startup")
async def startup_event():
    """Add some demo data"""
    print("\n" + "="*50)
    print("Face Recognition System - DEMO MODE")
    print("="*50)
    print("\nThis is a simplified demo without actual face recognition.")
    print("It simulates the API endpoints for testing.\n")
    
    # Add sample profiles
    demo_profiles = [
        {"user_id": "demo_001", "name": "John Doe", "department": "IT"},
        {"user_id": "demo_002", "name": "Jane Smith", "department": "HR"},
        {"user_id": "demo_003", "name": "Bob Johnson", "department": "Sales"}
    ]
    
    for profile_data in demo_profiles:
        user_id = profile_data["user_id"]
        profiles_db[user_id] = {
            "user_id": user_id,
            "name": profile_data["name"],
            "metadata": {"department": profile_data.get("department", "")},
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "face_count": random.randint(1, 5)
        }
        face_embeddings[user_id] = np.random.randn(512)
    
    print(f"Loaded {len(profiles_db)} demo profiles")
    print("\nAccess the application at:")
    print("  Web UI: http://localhost:8000")
    print("  API Docs: http://localhost:8000/docs")
    print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    # Run the demo server
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)