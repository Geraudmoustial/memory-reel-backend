"""
Storage Service - Handles file uploads/downloads with Supabase Storage
"""
import os
from supabase import create_client, Client
from dotenv import load_dotenv
import shutil

load_dotenv()

# Configuration
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
BUCKET_NAME = "memory-reel"

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing Supabase credentials in .env")

# Initialize Client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

def ensure_bucket_exists():
    """Ensure the target bucket exists."""
    try:
        buckets = supabase.storage.list_buckets()
        bucket_names = [b.name for b in buckets]
        if BUCKET_NAME not in bucket_names:
            print(f"Creating bucket: {BUCKET_NAME}")
            supabase.storage.create_bucket(BUCKET_NAME, options={'public': True})
    except Exception as e:
        print(f"Error checking/creating bucket: {e}")

def upload_file(local_path: str, remote_path: str) -> str:
    """
    Upload a file to Supabase Storage.
    Returns the public URL of the uploaded file.
    """
    try:
        with open(local_path, 'rb') as f:
            supabase.storage.from_(BUCKET_NAME).upload(
                path=remote_path,
                file=f,
                file_options={"content-type": "video/mp4", "upsert": "true"}
            )
        
        # Get public URL
        public_url = supabase.storage.from_(BUCKET_NAME).get_public_url(remote_path)
        return public_url
    except Exception as e:
        print(f"Upload failed: {e}")
        raise e

def get_public_url(remote_path: str) -> str:
    """Get the public URL for a file."""
    return supabase.storage.from_(BUCKET_NAME).get_public_url(remote_path)

def download_file(remote_path: str, local_path: str):
    """
    Download a file from Supabase Storage to local path.
    Useful for processing videos locally (OpenCV needs a local file).
    """
    try:
        data = supabase.storage.from_(BUCKET_NAME).download(remote_path)
        with open(local_path, 'wb') as f:
            f.write(data)
        return local_path
    except Exception as e:
        print(f"Download failed: {e}")
        raise e

def delete_file(remote_path: str):
    """Delete a file from storage."""
    try:
        supabase.storage.from_(BUCKET_NAME).remove([remote_path])
    except Exception as e:
        print(f"Delete failed: {e}")
        raise e

# Initial check
ensure_bucket_exists()
