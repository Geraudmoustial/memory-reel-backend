from moviepy import VideoFileClip
import inspect

print("MoviePy Version Check")
try:
    import moviepy
    print(f"MoviePy version: {moviepy.__version__}")
except:
    print("Could not get version")

print("\nVideoFileClip Attributes:")
# Create a dummy class to check attributes if we can't instantiate without a file
print(dir(VideoFileClip))

print("\nChecking for 'sub' methods:")
for method in dir(VideoFileClip):
    if 'sub' in method:
        print(f" - {method}")
