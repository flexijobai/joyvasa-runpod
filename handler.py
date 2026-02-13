#!/usr/bin/env python3
"""RunPod Serverless Handler for JoyVASA (Audio-Driven LivePortrait Avatar)"""
import runpod
import base64
import os
import sys
import tempfile
import subprocess
import time

sys.path.insert(0, '/app/joyvasa')

# Global model (loaded once on cold start)
PIPELINE = None

def load_model():
    """Load JoyVASA pipeline once on worker start."""
    global PIPELINE
    if PIPELINE is not None:
        return PIPELINE

    print("Loading JoyVASA pipeline...")
    start = time.time()

    try:
        # Import JoyVASA inference module
        from joyvasa_inference import JoyVASAPipeline
        PIPELINE = JoyVASAPipeline(
            model_dir='/app/joyvasa/pretrained_models'
        )
    except ImportError:
        # Fallback: try alternative import paths
        try:
            from inference import InferencePipeline
            PIPELINE = InferencePipeline(
                model_dir='/app/joyvasa/pretrained_models'
            )
        except ImportError as e:
            print(f"Import error: {e}")
            print("Available modules:")
            os.system("ls -la /app/joyvasa/*.py")
            raise

    elapsed = time.time() - start
    print(f"Model loaded in {elapsed:.1f}s")
    return PIPELINE


def handler(job):
    """
    RunPod handler for JoyVASA avatar generation.

    Input:
        audio_base64: str - Base64 encoded WAV/MP3 audio
        image_base64: str - Base64 encoded PNG/JPG portrait image
        fps: int - Output video FPS (default: 25)
        output_format: str - "mp4" or "webm" (default: "mp4")

    Output:
        video_base64: str - Base64 encoded output video
        duration: float - Video duration in seconds
        generation_time: float - Processing time in seconds
    """
    job_input = job["input"]

    # Validate required inputs
    audio_b64 = job_input.get("audio_base64")
    image_b64 = job_input.get("image_base64")

    if not audio_b64:
        return {"error": "audio_base64 is required"}
    if not image_b64:
        return {"error": "image_base64 is required"}

    fps = job_input.get("fps", 25)
    output_format = job_input.get("output_format", "mp4")

    # Create temp directory for this job
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save audio
        audio_bytes = base64.b64decode(audio_b64)
        audio_ext = "wav"
        if audio_bytes[:3] == b'\xff\xfb\x90' or audio_bytes[:2] == b'\xff\xfb' or audio_bytes[:3] == b'ID3':
            audio_ext = "mp3"
        audio_path = os.path.join(tmpdir, f"input_audio.{audio_ext}")
        with open(audio_path, "wb") as f:
            f.write(audio_bytes)

        # Convert to WAV if MP3 (JoyVASA expects WAV)
        if audio_ext == "mp3":
            wav_path = os.path.join(tmpdir, "input_audio.wav")
            subprocess.run([
                "ffmpeg", "-y", "-i", audio_path,
                "-ar", "16000", "-ac", "1", wav_path
            ], capture_output=True)
            audio_path = wav_path

        # Save image
        image_bytes = base64.b64decode(image_b64)
        image_ext = "png"
        if image_bytes[:2] == b'\xff\xd8':
            image_ext = "jpg"
        image_path = os.path.join(tmpdir, f"input_image.{image_ext}")
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        # Output path
        output_path = os.path.join(tmpdir, f"output.{output_format}")

        # Load model and run inference
        start = time.time()
        pipeline = load_model()

        try:
            pipeline.generate(
                audio_path=audio_path,
                image_path=image_path,
                output_path=output_path,
                fps=fps
            )
        except AttributeError:
            # Try alternative method signature
            pipeline.run(
                audio=audio_path,
                source_image=image_path,
                output=output_path,
                fps=fps
            )

        generation_time = time.time() - start

        # Get video duration
        r = subprocess.run([
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", output_path
        ], capture_output=True, text=True)
        duration = float(r.stdout.strip()) if r.stdout.strip() else 0.0

        # Read output video
        with open(output_path, "rb") as f:
            video_bytes = f.read()

        video_b64 = base64.b64encode(video_bytes).decode("utf-8")

        return {
            "video_base64": video_b64,
            "duration": duration,
            "generation_time": generation_time,
            "fps": fps,
            "format": output_format,
            "video_size_kb": len(video_bytes) / 1024
        }


# Start RunPod serverless worker
runpod.serverless.start({"handler": handler})
