"""
Database models and configuration for Memory Reel
"""
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# Database setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Check for DATABASE_URL in environment, gracefully fallback to SQLite
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'memory_reel.db')}"
    print("WARNING: Using local SQLite database. Set DATABASE_URL for production.")
else:
    print("Connecting to Cloud Database...")

# Handle Postgres dialect adjustment if needed (Supabase uses 'postgres://' but SQLAlchemy needs 'postgresql://')
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Project(Base):
    """Project model - represents a baby/pet memory project"""
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    project_type = Column(String, default="Baby")  # Baby or Pet
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    clips = relationship("VideoClip", back_populates="project", cascade="all, delete-orphan")
    montages = relationship("Montage", back_populates="project", cascade="all, delete-orphan")


class VideoClip(Base):
    """VideoClip model - represents a single week's video clip"""
    __tablename__ = "video_clips"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    week_number = Column(Integer, nullable=False)
    filename = Column(String, nullable=False)
    original_filename = Column(String)
    file_path = Column(String, nullable=False)
    duration = Column(Integer)  # Duration in seconds
    file_size = Column(Integer)  # Size in bytes
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="clips")


class Montage(Base):
    """Montage model - represents a generated montage video"""
    __tablename__ = "montages"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    duration = Column(Integer)  # Duration in seconds
    file_size = Column(Integer)  # Size in bytes
    clip_count = Column(Integer)  # Number of clips included
    status = Column(String, default="pending")  # pending, processing, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)

    # Relationships
    project = relationship("Project", back_populates="montages")


def init_db():
    """Initialize the database tables"""
    Base.metadata.create_all(bind=engine)
    print("Database initialized successfully!")


def get_db():
    """Dependency to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
