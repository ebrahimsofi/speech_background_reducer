import subprocess
import os
import sys

def check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def extract_audio(video_path: str, audio_path: str, sr: int = 16000):
    """
    Extracts audio from video file to wav.
    """
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found in PATH")
        
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn", # No video
        "-ac", "1", # Downmix to mono? Or keep stereo? Project req says "Handle mono and stereo". Let's keep original if possible, or force stereo/mono. 
        # DeepFilterNet is mono/stereo compatible. Let's strictly downmix or not?
        # Let's keep original channel count usually, but safely we can force wav.
        "-ar", str(sr),
        audio_path
    ]
    
    # Check for stereo/mono in input?
    # Actually, let's just let ffmpeg handle it. standard wav output.
    
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

def replace_audio(video_path: str, audio_path: str, output_path: str):
    """
    Remux video with new audio.
    """
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found in PATH")
        
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-map", "0:v", # Output video from 1st input
        "-map", "1:a", # Output audio from 2nd input
        "-c:v", "copy", # Copy video stream (fast)
        "-c:a", "aac", # Encode audio to aac (good for mp4 containers)
        "-b:a", "192k",
        "-shortest", # Clip to shortest stream
        output_path
    ]
    
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

def is_video(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in [".mp4", ".mov", ".mkv", ".avi", ".webm"]
