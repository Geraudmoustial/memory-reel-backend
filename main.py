"""
Memory Reel Backend API
FastAPI server for video upload and montage generation
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from typing import List, Optional
import os
import shutil
import uuid
from datetime import datetime

from database import init_db, get_db, Project, VideoClip, Montage
from services.montage_service import create_montage, process_and_cache_clip, delete_cached_clip
from services import storage_service
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("server.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Lifespan event handler (replaces deprecated on_event)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    logger.info("Memory Reel API started!")
    yield
    # Shutdown (if needed)
    logger.info("Memory Reel API shutting down...")


# Initialize FastAPI app
app = FastAPI(
    title="Memory Reel API",
    description="Backend API for Memory Reel - Video montage generation app",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration for React Native
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for mobile app
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"Incoming request: {request.method} {request.url}")
    try:
        response = await call_next(request)
        logger.info(f"Completed request: {response.status_code}")
        return response
    except Exception as e:
        logger.error(f"Request failed: {str(e)}")
        raise e

# Directory setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MUSIC_DIR = os.path.join(BASE_DIR, "media", "music")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MUSIC_DIR, exist_ok=True)


# ... (create_project, list_projects remain same)

@app.get("/api/projects/{project_id}")
async def get_project(project_id: int, db: Session = Depends(get_db)):
    """Get project details with clips"""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    clips = []
    for c in project.clips:
        # Determine video URL: Cloud vs Local
        if "uploads/" in c.file_path and not os.path.isabs(c.file_path):
             # It's a cloud path (e.g. "uploads/filename.mp4")
             video_url = storage_service.get_public_url(c.file_path)
        else:
             # It's a local file (legacy)
             video_url = f"/uploads/{c.filename}"
             
        clips.append({
            "id": c.id,
            "week_number": c.week_number,
            "filename": c.filename,
            "duration": c.duration,
            "uploaded_at": c.uploaded_at.isoformat(),
            "video_url": video_url
        })

    # Get latest montage
    latest_montage = db.query(Montage).filter(
        Montage.project_id == project_id,
        Montage.status == "completed"
    ).order_by(Montage.created_at.desc()).first()

    montage_info = None
    if latest_montage:
        # Determine montage URL
        if "output/" in latest_montage.file_path and not os.path.isabs(latest_montage.file_path):
            video_url = storage_service.get_public_url(latest_montage.file_path)
        else:
            video_url = f"/output/{latest_montage.filename}"

        montage_info = {
            "id": latest_montage.id,
            "filename": latest_montage.filename,
            "duration": latest_montage.duration,
            "clip_count": latest_montage.clip_count,
            "video_url": video_url,
            "created_at": latest_montage.created_at.isoformat()
        }

    return {
        "id": project.id,
        "name": project.name,
        "project_type": project.project_type,
        "clips": clips,
        "clip_count": len(clips),
        "montage": montage_info,
        "created_at": project.created_at.isoformat()
    }


# ============== VIDEO CLIP ENDPOINTS ==============

@app.post("/api/projects/{project_id}/clips")
async def upload_clip(
    project_id: int,
    week_number: int,
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload a video clip for a specific week.
    This will trigger montage regeneration if there are 2+ clips.
    """
    # Verify project exists
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Generate unique filename
    file_ext = os.path.splitext(video.filename)[1] or ".mp4"
    unique_filename = f"project_{project_id}_week_{week_number}_{uuid.uuid4().hex[:8]}{file_ext}"
    file_path = os.path.join(UPLOADS_DIR, unique_filename)

    # Save uploaded file locally as temp
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
            
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Upload to Cloud Storage
        remote_path = f"uploads/{unique_filename}"
        print(f"Uploading to cloud: {remote_path}")
        public_url = storage_service.upload_file(file_path, remote_path)
        
        # We can keep the local file for immediate processing, or delete it
        # For now, let's keep it for cache processing, then process_and_cache_clip will handle it
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload video: {str(e)}")

    # Check if clip for this week already exists
    existing_clip = db.query(VideoClip).filter(
        VideoClip.project_id == project_id,
        VideoClip.week_number == week_number
    ).first()

    if existing_clip:
        # Delete old file from storage if it exists
        if "uploads/" in existing_clip.file_path:
             try:
                 storage_service.delete_file(existing_clip.file_path)
             except:
                 pass
                 
        # Update existing record
        existing_clip.filename = unique_filename
        existing_clip.file_path = remote_path # Store remote path
        existing_clip.file_size = file_size
        existing_clip.original_filename = video.filename
        existing_clip.uploaded_at = datetime.utcnow()
        clip = existing_clip
    else:
        # Create new clip record
        clip = VideoClip(
            project_id=project_id,
            week_number=week_number,
            filename=unique_filename,
            original_filename=video.filename,
            file_path=remote_path, # Store remote path
            file_size=file_size
        )
        db.add(clip)

    db.commit()
    db.refresh(clip)

    # Get total clip count
    total_clips = db.query(VideoClip).filter(VideoClip.project_id == project_id).count()

    # Process and cache the clip
    # We pass the LOCAL file_path for immediate processing since we have it
    background_tasks.add_task(process_and_cache_clip, file_path)

    # Trigger montage generation in background if we have 1+ clips
    if total_clips >= 1:
        background_tasks.add_task(generate_montage_task, project_id, db)

    return {
        "id": clip.id,
        "week_number": clip.week_number,
        "filename": clip.filename,
        "file_size": clip.file_size,
        "video_url": public_url,
        "total_clips": total_clips,
        "montage_queued": total_clips >= 1
    }


@app.get("/api/projects/{project_id}/clips")
async def list_clips(project_id: int, db: Session = Depends(get_db)):
    """List all clips for a project"""
    clips = db.query(VideoClip).filter(
        VideoClip.project_id == project_id
    ).order_by(VideoClip.week_number).all()

    return [{
        "id": c.id,
        "week_number": c.week_number,
        "filename": c.filename,
        "duration": c.duration,
        "file_size": c.file_size,
        "video_url": f"/uploads/{c.filename}",
        "uploaded_at": c.uploaded_at.isoformat()
    } for c in clips]


@app.delete("/api/projects/{project_id}/clips/{week_number}")
async def delete_clip(
    project_id: int,
    week_number: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Delete a clip and regenerate montage"""
    clip = db.query(VideoClip).filter(
        VideoClip.project_id == project_id,
        VideoClip.week_number == week_number
    ).first()

    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    # Delete file and its cached version
    if os.path.exists(clip.file_path):
        os.remove(clip.file_path)
    delete_cached_clip(clip.file_path)

    db.delete(clip)
    db.commit()

    # Regenerate montage
    total_clips = db.query(VideoClip).filter(VideoClip.project_id == project_id).count()
    if total_clips >= 1:
        background_tasks.add_task(generate_montage_task, project_id, db)

    return {"message": "Clip deleted", "remaining_clips": total_clips}


# ============== MONTAGE ENDPOINTS ==============

def generate_montage_task(project_id: int, db: Session):
    """Background task to generate montage"""
    # Create new database session for background task
    from database import SessionLocal
    db = SessionLocal()

    try:
        # Get all clips for project
        clips = db.query(VideoClip).filter(
            VideoClip.project_id == project_id
        ).order_by(VideoClip.week_number).all()

        if not clips:
            logger.warning(f"No clips found for project {project_id}")
            return

        # Get video paths
        video_paths = [c.file_path for c in clips]

        # Check for background music
        music_path = os.path.join(MUSIC_DIR, "background.mp3")
        if not os.path.exists(music_path):
            # Check default location
            music_path = os.path.join(BASE_DIR, "media", "Video testing", "music.mp3")
            if not os.path.exists(music_path):
                music_path = None

        # Create montage record
        montage = Montage(
            project_id=project_id,
            filename="pending",
            file_path="pending",
            status="processing"
        )
        db.add(montage)
        db.commit()
        db.refresh(montage)

        # Generate montage
        result = create_montage(video_paths, music_path=music_path)

        if result["status"] == "completed":
            montage.filename = result["filename"]
            montage.file_path = result["file_path"]
            montage.duration = result["duration"]
            montage.file_size = result["file_size"]
            montage.clip_count = result["clip_count"]
            montage.status = "completed"
            montage.completed_at = datetime.utcnow()
        else:
            montage.status = "failed"

        db.commit()
        db.commit()
        logger.info(f"Montage generation completed: {result}")

    except Exception as e:
        logger.exception(f"Error generating montage: {str(e)}")
    finally:
        db.close()


@app.post("/api/projects/{project_id}/montage/generate")
async def trigger_montage_generation(
    project_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Manually trigger montage generation"""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    clip_count = db.query(VideoClip).filter(VideoClip.project_id == project_id).count()
    if clip_count == 0:
        raise HTTPException(status_code=400, detail="No clips to create montage")

    background_tasks.add_task(generate_montage_task, project_id, db)

    return {"message": "Montage generation started", "clip_count": clip_count}


@app.get("/api/projects/{project_id}/montage")
async def get_latest_montage(project_id: int, db: Session = Depends(get_db)):
    """Get the latest montage for a project"""
    montage = db.query(Montage).filter(
        Montage.project_id == project_id
    ).order_by(Montage.created_at.desc()).first()

    if not montage:
        return {"montage": None, "message": "No montage available"}

    return {
        "id": montage.id,
        "filename": montage.filename,
        "duration": montage.duration,
        "file_size": montage.file_size,
        "clip_count": montage.clip_count,
        "status": montage.status,
        "video_url": f"/output/{montage.filename}" if montage.status == "completed" else None,
        "created_at": montage.created_at.isoformat(),
        "completed_at": montage.completed_at.isoformat() if montage.completed_at else None
    }


@app.get("/api/projects/{project_id}/montage/stream")
async def stream_montage(project_id: int, db: Session = Depends(get_db)):
    """Stream the latest completed montage"""
    montage = db.query(Montage).filter(
        Montage.project_id == project_id,
        Montage.status == "completed"
    ).order_by(Montage.created_at.desc()).first()

    if not montage:
        raise HTTPException(status_code=404, detail="No completed montage available")

    if not os.path.exists(montage.file_path):
        raise HTTPException(status_code=404, detail="Montage file not found")

    return FileResponse(
        montage.file_path,
        media_type="video/mp4",
        filename=montage.filename
    )


# ============== HEALTH CHECK ==============

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Memory Reel API",
        "version": "1.0.0"
    }


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to Memory Reel API",
        "docs": "/docs",
        "health": "/api/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
