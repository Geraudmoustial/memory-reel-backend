"""
Master Director Engine
Creates emotional narrative montages with robust duration handling and cinematic effects
"""

import cv2
import numpy as np
from moviepy import VideoFileClip, AudioFileClip, CompositeVideoClip, concatenate_videoclips, CompositeAudioClip
import moviepy.video.fx as vfx
import moviepy.audio.fx as afx
import librosa
import os
import logging

logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "../media/Video testing")
OUTPUT_DIR = os.path.join(BASE_DIR, "../output")
VIDEO_FILES = ["week1.mp4", "week2.mp4", "week3.mp4", "week4.mp4"]
MUSIC_FILE = "music.mp3"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "master_montage_final.mp4")

# Fixed parameters
CLIP_DURATION = 4.0  # seconds - EXPLICIT duration for each clip
TRANSITION_DURATION = 1.5  # seconds - dreamy crossfade
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_ASPECT_RATIO = TARGET_WIDTH / TARGET_HEIGHT  # 9:16
KEN_BURNS_ZOOM = 1.10  # 10% zoom
ORIGINAL_AUDIO_VOLUME = 0.15  # 15% of original audio
MUSIC_VOLUME = 0.25  # 25% of music volume


def validate_duration(clips, label="Clips"):
    """
    Print duration validation information.
    """
    total_duration = sum(clip.duration for clip in clips)
    print(f"\n  [{label}] Duration Check:")
    for i, clip in enumerate(clips):
        print(f"    Clip {i+1}: {clip.duration:.2f}s")
    print(f"    Total: {total_duration:.2f}s")
    return total_duration


def analyze_music_beats(music_path):
    """
    Analyze music to detect BPM and beat timestamps.
    """
    logger.info(f"Analyzing music: {music_path}")

    # Load audio file
    y, sr = librosa.load(music_path)

    # Detect tempo and beats
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr)

    # Extract scalar tempo
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0]) if len(tempo) > 0 else float(tempo)
    else:
        tempo = float(tempo)

    print(f"  BPM: {tempo:.1f}")
    print(f"  Total beats detected: {len(beat_times)}")
    print(f"  Beat interval: {60.0/tempo:.2f}s per beat")

    return tempo, beat_times


def find_nearest_beat(target_time, beat_times):
    """
    Find the nearest beat timestamp to a target time.
    """
    if len(beat_times) == 0:
        return target_time

    nearest_idx = np.argmin(np.abs(beat_times - target_time))
    return float(beat_times[nearest_idx])


def analyze_motion_simple(video_path, max_duration=10.0):
    """
    Quick motion analysis to find the most active segment.
    """
    print(f"  Analyzing motion...")
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = min(frame_count / fps, max_duration)

    motion_scores = []
    prev_frame = None
    frame_idx = 0
    max_frames = int(max_duration * fps)

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Downsample for faster processing
        frame = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if prev_frame is not None:
            frame_diff = cv2.absdiff(prev_frame, gray)
            motion_score = np.sum(frame_diff)
            motion_scores.append((frame_idx / fps, motion_score))

        prev_frame = gray
        frame_idx += 1

    cap.release()

    if len(motion_scores) == 0:
        return 0.0

    # Find peak motion
    best_time = max(motion_scores, key=lambda x: x[1])[0]
    print(f"    Peak motion at {best_time:.2f}s")
    return best_time


def apply_warm_tone_filter(clip):
    """
    Apply a warm-tone color filter for visual unity.
    Adds slight warmth and softness to the image.
    """
    def warm_filter(image):
        # Convert to float for processing
        img = image.astype(np.float32)

        # Apply warm tone: boost reds, slightly boost greens, reduce blues
        img[:, :, 0] = np.clip(img[:, :, 0] * 1.15, 0, 255)  # Red channel
        img[:, :, 1] = np.clip(img[:, :, 1] * 1.05, 0, 255)  # Green channel
        img[:, :, 2] = np.clip(img[:, :, 2] * 0.92, 0, 255)  # Blue channel

        # Slight saturation boost
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.1, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        return result

    print(f"  Applying warm-tone filter...")
    return clip.image_transform(warm_filter)


def apply_ken_burns_zoom(clip, zoom_ratio=1.10):
    """
    Apply Ken Burns effect: slow zoom from 1.0x to zoom_ratio.
    """
    w, h = clip.size
    duration = clip.duration

    def zoom_at_time(t):
        progress = t / duration if duration > 0 else 0
        return 1.0 + (zoom_ratio - 1.0) * progress

    def zoom_frame(get_frame, t):
        frame = get_frame(t)
        zoom = zoom_at_time(t)

        zoomed_w = int(w / zoom)
        zoomed_h = int(h / zoom)

        x1 = (w - zoomed_w) // 2
        y1 = (h - zoomed_h) // 2
        x2 = x1 + zoomed_w
        y2 = y1 + zoomed_h

        cropped = frame[y1:y2, x1:x2]
        resized = cv2.resize(cropped, (w, h))

        return resized

    print(f"  Applying Ken Burns zoom (1.0x -> {zoom_ratio}x)...")
    return clip.transform(zoom_frame)


def crop_and_resize_to_target(clip, target_width=1080, target_height=1920):
    """
    Crop and resize clip to exact target resolution (1080x1920).
    """
    w, h = clip.size
    target_ratio = target_width / target_height
    current_ratio = w / h

    # Crop to target aspect ratio first
    if current_ratio > target_ratio:
        # Too wide, crop width
        new_width = int(h * target_ratio)
        new_height = h
        x1 = (w - new_width) // 2
        y1 = 0
    else:
        # Too tall, crop height
        new_width = w
        new_height = int(w / target_ratio)
        x1 = 0
        y1 = (h - new_height) // 2

    cropped = clip.cropped(x1=x1, y1=y1, width=new_width, height=new_height)

    # Resize to exact target resolution
    resized = cropped.resized((target_width, target_height))

    print(f"  Resized from {w}x{h} to {target_width}x{target_height}")
    return resized


def process_single_clip(video_path, clip_duration, start_time=None):
    """
    Process a single clip with EXPLICIT duration control.
    Returns a clip of EXACTLY clip_duration seconds.
    """
    logger.info(f"PROCESSING: {video_path}")

    full_path = os.path.join(VIDEO_DIR, video_path)

    if not os.path.exists(full_path):
        print(f"  ERROR: File not found!")
        return None

    # Load full video
    video = VideoFileClip(full_path)
    logger.info(f"  Source video duration: {video.duration:.2f}s")

    # Determine start time
    if start_time is None:
        start_time = analyze_motion_simple(full_path, max_duration=video.duration)

    # EXPLICIT SUBCLIP EXTRACTION
    end_time = min(start_time + clip_duration, video.duration)
    actual_duration = end_time - start_time

    if actual_duration < clip_duration:
        print(f"  WARNING: Video too short, using {actual_duration:.2f}s instead of {clip_duration:.2f}s")
        # Adjust start time if possible
        if video.duration >= clip_duration:
            start_time = max(0, video.duration - clip_duration)
            end_time = video.duration
            actual_duration = clip_duration
            print(f"  Adjusted to use end segment: {start_time:.2f}s to {end_time:.2f}s")

    print(f"  Extracting: {start_time:.2f}s to {end_time:.2f}s ({actual_duration:.2f}s)")

    # Extract subclip
    clip = video.with_subclip(start_time, end_time)

    # Validate duration
    print(f"  Subclip duration: {clip.duration:.2f}s")

    # Crop and resize to target resolution
    clip = crop_and_resize_to_target(clip, TARGET_WIDTH, TARGET_HEIGHT)

    # Apply warm tone filter
    clip = apply_warm_tone_filter(clip)

    # Apply Ken Burns zoom
    clip = apply_ken_burns_zoom(clip, zoom_ratio=KEN_BURNS_ZOOM)

    # Store original audio at reduced volume
    if clip.audio is not None:
        clip = clip.with_audio(clip.audio.with_volume_scaled(ORIGINAL_AUDIO_VOLUME))
        print(f"  Original audio preserved at {ORIGINAL_AUDIO_VOLUME*100:.0f}% volume")

    # Final validation
    print(f"  Final clip duration: {clip.duration:.2f}s")

    # video.close()

    return clip


def create_concatenated_montage(clips, transition_duration=1.5):
    """
    Concatenate clips with crossfade transitions using method='compose'.
    """
    print(f"\n{'='*60}")
    print("CONCATENATING CLIPS")
    print("="*60)

    if len(clips) == 0:
        print("  ERROR: No clips to concatenate!")
        return None

    # Validate input clips
    validate_duration(clips, "Input Clips")

    # Apply crossfade transitions
    processed_clips = []

    for i, clip in enumerate(clips):
        if i == 0:
            # First clip: fade out at end
            processed = clip.with_effects([vfx.CrossFadeOut(transition_duration)])
        elif i == len(clips) - 1:
            # Last clip: fade in at start
            processed = clip.with_effects([vfx.CrossFadeIn(transition_duration)])
        else:
            # Middle clips: both fade in and out
            processed = clip.with_effects([
                vfx.CrossFadeIn(transition_duration),
                vfx.CrossFadeOut(transition_duration)
            ])

        processed_clips.append(processed)

    print(f"\n  Creating composite with overlapping transitions...")

    # Build composite with overlapping clips
    composite_clips = []
    current_time = 0

    for i, clip in enumerate(processed_clips):
        if i == 0:
            composite_clips.append(clip)
            current_time = clip.duration - transition_duration
        else:
            positioned = clip.with_start(current_time)
            composite_clips.append(positioned)
            if i < len(processed_clips) - 1:
                current_time += clip.duration - transition_duration
            else:
                current_time += clip.duration

    final = CompositeVideoClip(composite_clips)

    print(f"\n  Final montage duration: {final.duration:.2f}s")

    return final


def add_music_with_ducking(video_clip, music_path, music_volume=0.25, fade_duration=2.0):
    """
    Add background music with audio ducking.
    """
    print(f"\n{'='*60}")
    print("ADDING MUSIC WITH DUCKING")
    print("="*60)

    # Load music
    music = AudioFileClip(music_path)
    video_duration = video_clip.duration

    print(f"  Video duration: {video_duration:.2f}s")
    print(f"  Music duration: {music.duration:.2f}s")

    # Trim to video duration (or loop if needed)
    if music.duration >= video_duration:
        # Music is long enough, just trim it
        music = music.with_subclip(0, video_duration)
    else:
        # Music is too short - need to loop
        # Create a simple loop by concatenating the AudioFileClip multiple times
        loops_needed = int(np.ceil(video_duration / music.duration))
        print(f"  Looping music {loops_needed} times...")

        # For audio looping, we need to use AudioFileClip and set_duration
        music = music.with_duration(video_duration).audio_loop()

    # Apply fade in/out
    print(f"  Applying {fade_duration}s fade in/out...")
    music = music.with_effects([
        afx.AudioFadeIn(fade_duration),
        afx.AudioFadeOut(fade_duration)
    ])

    # Apply volume
    music = music.with_volume_scaled(music_volume)
    print(f"  Music volume: {music_volume*100:.0f}%")

    # Mix with video audio
    if video_clip.audio is not None:
        print(f"  Mixing music with original audio...")
        final_audio = CompositeAudioClip([video_clip.audio, music])
    else:
        print(f"  Using music as primary audio...")
        final_audio = music

    video_with_music = video_clip.with_audio(final_audio)

    return video_with_music


def main():
    """
    Master Director: Create emotional narrative montage.
    """
    print("="*60)
    print("MASTER DIRECTOR ENGINE")
    print("="*60)

    # Step 1: Analyze music for beat sync
    music_path = os.path.join(VIDEO_DIR, MUSIC_FILE)

    if not os.path.exists(music_path):
        print(f"\nWARNING: Music file not found at {music_path}")
        print("Proceeding without beat synchronization...")
        tempo = None
        beat_times = []
    else:
        tempo, beat_times = analyze_music_beats(music_path)

    # Step 2: Process each video clip with EXPLICIT duration
    print(f"\n{'='*60}")
    print(f"EXTRACTING {len(VIDEO_FILES)} CLIPS")
    print(f"Each clip will be EXACTLY {CLIP_DURATION}s")
    print("="*60)

    processed_clips = []

    for i, video_file in enumerate(VIDEO_FILES):
        clip = process_single_clip(video_file, CLIP_DURATION)

        if clip is not None:
            processed_clips.append(clip)
        else:
            print(f"  Skipping {video_file}")

    if len(processed_clips) == 0:
        print("\nERROR: No clips were successfully processed!")
        return

    # Step 3: Validate total duration BEFORE concatenation
    print(f"\n{'='*60}")
    print("PRE-CONCATENATION VALIDATION")
    print("="*60)
    total_before = validate_duration(processed_clips, "Processed Clips")
    expected_final = total_before - (len(processed_clips) - 1) * TRANSITION_DURATION
    print(f"\n  Expected final duration (with overlaps): {expected_final:.2f}s")

    # Step 4: Concatenate with transitions
    final_video = create_concatenated_montage(
        processed_clips,
        transition_duration=TRANSITION_DURATION
    )

    if final_video is None:
        print("\nERROR: Failed to create montage!")
        return

    # Step 5: Add music with proper audio mixing
    print(f"\n{'='*60}")
    print("ADDING BACKGROUND MUSIC")
    print("="*60)

    if os.path.exists(music_path):
        # Load music audio
        print(f"Loading music from {music_path}...")
        music_audio = AudioFileClip(music_path)

        # Match music duration to video duration
        video_duration = final_video.duration
        print(f"  Video duration: {video_duration:.2f}s")
        print(f"  Music duration: {music_audio.duration:.2f}s")

        if music_audio.duration > video_duration:
            # Trim music to match video
            music_audio = music_audio.with_subclip(0, video_duration)
            print(f"  Trimmed music to {video_duration:.2f}s")
        else:
            print(f"  Music is shorter than video, using full music track")

        # Apply fade in/out to music
        print(f"  Applying 2.0s fade in/out to music...")
        music_audio = music_audio.with_effects([
            afx.AudioFadeIn(2.0),
            afx.AudioFadeOut(2.0)
        ])

        # Reduce music volume to 25%
        music_audio = music_audio.with_volume_scaled(MUSIC_VOLUME)
        print(f"  Music volume set to {MUSIC_VOLUME*100:.0f}%")

        # Mix with original video audio if it exists
        if final_video.audio is not None:
            print(f"  Mixing music with original video audio (at {ORIGINAL_AUDIO_VOLUME*100:.0f}% volume)...")
            # Composite both audio tracks
            mixed_audio = CompositeAudioClip([final_video.audio, music_audio])
            # CRITICAL: Use with_audio and reassign to variable
            final_video = final_video.with_audio(mixed_audio)
            print(f"  Audio tracks successfully mixed")
        else:
            print(f"  No original audio, using music only...")
            # CRITICAL: Use with_audio and reassign to variable
            final_video = final_video.with_audio(music_audio)
    else:
        print(f"  WARNING: Music file not found at {music_path}")
        print(f"  Exporting with original video audio only")

    # Step 6: Final validation before export
    print(f"\n{'='*60}")
    print("FINAL VALIDATION")
    print("="*60)
    print(f"  Resolution: {final_video.size[0]}x{final_video.size[1]}")
    print(f"  Duration: {final_video.duration:.2f}s")
    print(f"  FPS: {final_video.fps}")
    print(f"  Has audio: {final_video.audio is not None}")

    if final_video.duration < 5.0:
        print(f"\n  WARNING: Final duration is only {final_video.duration:.2f}s!")
        print(f"  This is suspiciously short. Expected around {expected_final:.2f}s")

    # Step 7: Export with audio
    print(f"\n{'='*60}")
    print("EXPORTING FINAL VIDEO")
    print("="*60)
    print(f"Output: {OUTPUT_FILE}")
    print(f"Resolution: {TARGET_WIDTH}x{TARGET_HEIGHT}")
    print(f"Duration: {final_video.duration:.2f}s")

    final_video.write_videofile(
        OUTPUT_FILE,
        codec='libx264',
        audio_codec='aac',  # CRITICAL: Specify audio codec
        fps=30,
        preset='medium',
        bitrate='8000k'
    )

    # Cleanup
    for clip in processed_clips:
        clip.close()
    final_video.close()

    print(f"\n{'='*60}")
    logger.info(f"SUCCESS! Master montage saved to: {OUTPUT_FILE}")
    print(f"Final stats:")
    print(f"  - Clips processed: {len(processed_clips)}")
    print(f"  - Duration: {final_video.duration:.2f}s")
    print(f"  - Resolution: {TARGET_WIDTH}x{TARGET_HEIGHT}")
    if tempo:
        print(f"  - Music BPM: {tempo:.1f}")
    print("="*60)


if __name__ == "__main__":
    main()
