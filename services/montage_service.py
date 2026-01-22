"""
Montage Service - Handles video montage generation
Wraps the master_director_engine for API usage
"""
import os
import cv2
import numpy as np
from moviepy import VideoFileClip, AudioFileClip, CompositeVideoClip, CompositeAudioClip
import moviepy.video.fx as vfx
import moviepy.audio.fx as afx
from datetime import datetime
import uuid
from services import storage_service

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MUSIC_DIR = os.path.join(BASE_DIR, "media", "music")
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")

# Ensure directories exist
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MUSIC_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Fixed parameters
CLIP_DURATION = 4.0  # seconds per clip
TRANSITION_DURATION = 1.5  # crossfade duration
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
KEN_BURNS_ZOOM = 1.10
ORIGINAL_AUDIO_VOLUME = 0.15
MUSIC_VOLUME = 0.25

def process_single_clip(video_path, clip_duration=CLIP_DURATION):
    """Process a single clip with effects and duration control."""
    local_path = video_path
    
    # Handle Cloud Storage Paths
    if "uploads/" in video_path and not os.path.exists(video_path):
        print(f"[PROCESS] Detected cloud path: {video_path}")
        try:
            # Use local uploads folder as cache
            filename = os.path.basename(video_path)
            local_path = os.path.join(UPLOADS_DIR, filename)
            
            if not os.path.exists(local_path):
                print(f"[PROCESS] Downloading to: {local_path}")
                storage_service.download_file(video_path, local_path)
        except Exception as e:
            print(f"ERROR: Failed to download {video_path}: {e}")
            return None

    if not os.path.exists(local_path):
        print(f"ERROR: File not found: {local_path}")
        return None


    video = VideoFileClip(local_path)

    # Find best start time based on motion
    start_time = analyze_motion_simple(video_path, max_duration=video.duration)

    # Extract subclip
    end_time = min(start_time + clip_duration, video.duration)
    actual_duration = end_time - start_time

    if actual_duration < clip_duration and video.duration >= clip_duration:
        start_time = max(0, video.duration - clip_duration)
        end_time = video.duration

    clip = video.with_subclip(start_time, end_time)

    # Apply effects
    clip = crop_and_resize_to_target(clip, TARGET_WIDTH, TARGET_HEIGHT)
    clip = apply_warm_tone_filter(clip)
    clip = apply_ken_burns_zoom(clip, zoom_ratio=KEN_BURNS_ZOOM)

    # Reduce original audio volume
    if clip.audio is not None:
        clip = clip.with_audio(clip.audio.with_effects([afx.MultiplyVolume(ORIGINAL_AUDIO_VOLUME)]))

    return clip


def get_cached_path(video_path: str) -> str:
    """Get the cache file path for a given video."""
    filename = os.path.basename(video_path)
    name, _ = os.path.splitext(filename)
    return os.path.join(CACHE_DIR, f"{name}_processed.mp4")


def is_cached(video_path: str) -> bool:
    """Check if a processed version of the video exists in cache."""
    cached_path = get_cached_path(video_path)
    return os.path.exists(cached_path) and is_valid_video(cached_path)


def is_valid_video(video_path: str) -> bool:
    """Check if a video file is valid and not corrupted."""
    try:
        clip = VideoFileClip(video_path)
        duration = clip.duration
        clip.close()
        return duration > 0
    except Exception:
        return False


def process_and_cache_clip(video_path: str) -> dict:
    """
    Process a video clip and save it to cache for fast montage generation.
    Called as a background task when a video is uploaded.

    Args:
        video_path: Full path to the uploaded video file

    Returns:
        dict with status and cached file info
    """
    print(f"[CACHE] Processing clip for cache: {video_path}")

    if not os.path.exists(video_path):
        print(f"[CACHE] ERROR: File not found: {video_path}")
        return {"status": "failed", "error": "File not found"}

    cached_path = get_cached_path(video_path)

    # Skip if already cached
    if os.path.exists(cached_path):
        print(f"[CACHE] Already cached: {cached_path}")
        return {"status": "already_cached", "cached_path": cached_path}

    try:
        # Process the clip (motion analysis, resize, filters, Ken Burns)
        clip = process_single_clip(video_path)

        if clip is None:
            return {"status": "failed", "error": "Failed to process clip"}

        # Write to temp file first, then rename (atomic operation to avoid corruption)
        temp_path = cached_path + ".tmp"
        print(f"[CACHE] Writing to temp: {temp_path}")
        clip.write_videofile(
            temp_path,
            codec='libx264',
            audio_codec='aac',
            fps=30,
            preset='ultrafast',
            bitrate='8000k'
        )

        clip.close()

        # Verify the temp file is valid before renaming
        if not is_valid_video(temp_path):
            os.remove(temp_path)
            return {"status": "failed", "error": "Generated cache file is corrupted"}

        # Atomic rename
        if os.path.exists(cached_path):
            os.remove(cached_path)
        os.rename(temp_path, cached_path)

        file_size = os.path.getsize(cached_path)
        print(f"[CACHE] SUCCESS! Cached clip: {cached_path} ({file_size} bytes)")

        return {
            "status": "cached",
            "cached_path": cached_path,
            "file_size": file_size
        }

    except Exception as e:
        print(f"[CACHE] ERROR caching clip: {str(e)}")
        # Clean up temp file if it exists
        temp_path = cached_path + ".tmp"
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return {"status": "failed", "error": str(e)}


def delete_cached_clip(video_path: str) -> bool:
    """Delete the cached version of a clip when the original is deleted."""
    cached_path = get_cached_path(video_path)
    if os.path.exists(cached_path):
        os.remove(cached_path)
        print(f"[CACHE] Deleted cached clip: {cached_path}")
        return True
    return False


def create_montage(video_paths: list, output_filename: str = None, music_path: str = None) -> dict:
    """
    Create a montage from multiple video clips.

    Args:
        video_paths: List of video file paths to include in montage
        output_filename: Optional custom output filename
        music_path: Optional path to background music

    Returns:
        dict with montage info (path, duration, file_size, status)
    """
    print(f"\n{'='*60}")
    print("CREATING MONTAGE")
    print(f"Processing {len(video_paths)} clips...")
    print("="*60)

    if not video_paths:
        return {"status": "failed", "error": "No video paths provided"}

    # Generate output filename if not provided
    if output_filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"montage_{timestamp}_{uuid.uuid4().hex[:8]}.mp4"

    output_path = os.path.join(OUTPUT_DIR, output_filename)

    try:
        # Load clips - use cached versions if available, otherwise process
        processed_clips = []
        for video_path in video_paths:
            cached_path = get_cached_path(video_path)
            clip = None

            # Try to load from cache if it exists and is valid
            if os.path.exists(cached_path):
                if is_valid_video(cached_path):
                    print(f"[MONTAGE] Loading from cache: {cached_path}")
                    clip = VideoFileClip(cached_path)
                else:
                    # Delete corrupted cache file
                    print(f"[MONTAGE] Removing corrupted cache: {cached_path}")
                    os.remove(cached_path)

            # Process on-the-fly if not cached or cache was invalid
            if clip is None:
                print(f"[MONTAGE] Processing (not cached): {video_path}")
                clip = process_single_clip(video_path)

            if clip is not None:
                processed_clips.append(clip)

        if not processed_clips:
            return {"status": "failed", "error": "No clips were successfully processed"}

        # Apply crossfade transitions
        transition_clips = []
        for i, clip in enumerate(processed_clips):
            if i == 0:
                processed = clip.with_effects([vfx.CrossFadeOut(TRANSITION_DURATION)])
            elif i == len(processed_clips) - 1:
                processed = clip.with_effects([vfx.CrossFadeIn(TRANSITION_DURATION)])
            else:
                processed = clip.with_effects([
                    vfx.CrossFadeIn(TRANSITION_DURATION),
                    vfx.CrossFadeOut(TRANSITION_DURATION)
                ])
            transition_clips.append(processed)

        # Build composite with overlapping clips
        composite_clips = []
        current_time = 0

        for i, clip in enumerate(transition_clips):
            if i == 0:
                composite_clips.append(clip)
                current_time = clip.duration - TRANSITION_DURATION
            else:
                positioned = clip.with_start(current_time)
                composite_clips.append(positioned)
                if i < len(transition_clips) - 1:
                    current_time += clip.duration - TRANSITION_DURATION
                else:
                    current_time += clip.duration

        final_video = CompositeVideoClip(composite_clips)
        print(f"Montage duration: {final_video.duration:.2f}s")

        # Add background music if provided
        if music_path and os.path.exists(music_path):
            print(f"Adding background music: {music_path}")
            music_audio = AudioFileClip(music_path)

            if music_audio.duration > final_video.duration:
                music_audio = music_audio.with_subclip(0, final_video.duration)

            music_audio = music_audio.with_effects([
                afx.AudioFadeIn(2.0),
                afx.AudioFadeOut(2.0),
                afx.MultiplyVolume(MUSIC_VOLUME)
            ])

            if final_video.audio is not None:
                mixed_audio = CompositeAudioClip([final_video.audio, music_audio])
                final_video = final_video.with_audio(mixed_audio)
            else:
                final_video = final_video.with_audio(music_audio)

        # Export
        print(f"Exporting to: {output_path}")
        final_video.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            fps=30,
            preset='medium',
            bitrate='8000k'
        )

        # Get file size
        file_size = os.path.getsize(output_path)
        duration = int(final_video.duration)

        # Cleanup
        for clip in processed_clips:
            clip.close()
        final_video.close()

        # UPLOAD MONTAGE TO CLOUD
        remote_path = f"output/{output_filename}"
        print(f"[MONTAGE] Uploading result to cloud: {remote_path}")
        public_url = storage_service.upload_file(output_path, remote_path)
        
        # We can optionally delete the local file, but keep for cache/backup

        print(f"SUCCESS! Montage created: {output_path}")

        return {
            "status": "completed",
            "filename": output_filename,
            "file_path": remote_path, # Store remote path logic
            "duration": duration,
            "file_size": file_size,
            "clip_count": len(processed_clips),
            "video_url": public_url
        }

    except Exception as e:
        print(f"ERROR creating montage: {str(e)}")
        return {
            "status": "failed",
            "error": str(e)
        }


if __name__ == "__main__":
    # Test with sample videos
    test_videos = [
        os.path.join(BASE_DIR, "media", "Video testing", "week1.mp4"),
        os.path.join(BASE_DIR, "media", "Video testing", "week2.mp4"),
    ]

    music = os.path.join(BASE_DIR, "media", "Video testing", "music.mp3")

    result = create_montage(test_videos, music_path=music)
    print(result)
