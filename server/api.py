from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import shutil
import os
import tempfile
import torch
import torchaudio
from fastapi import BackgroundTasks
from src.inference import InferenceEngine

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/process")
async def process_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: str = Form("fast")
):
    if mode not in ["fast", "strong", "hybrid"]:
        raise HTTPException(status_code=400, detail="Invalid mode")
    
    # Create a temp directory for this request
    # We use a unique dir to avoid collisions
    temp_dir = tempfile.mkdtemp()
    
    try:
        input_path = os.path.join(temp_dir, file.filename)
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        output_filename = f"cleaned_{file.filename}"
        output_path = os.path.join(temp_dir, output_filename)
        
        # Determine target SR? Default 16k or 48k?
        # Let's verify file type.
        # Engine handles video detection internally via file extension.
        
        engine = InferenceEngine(mode=mode)
        # Run synchronously (should ideally be in threadpool, but fine for demo)
        engine.run(input_path, output_path)
        
        # Schedule cleanup
        background_tasks.add_task(shutil.rmtree, temp_dir)
        
        return FileResponse(
            output_path, 
            filename=output_filename, 
            media_type="application/octet-stream"
        )
        
    except Exception as e:
        # Cleanup if error
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/demo_sample")
def get_demo_sample():
    """Returns a synthetic noisy wav file for testing."""
    # Check if we already have one
    demo_path = "server_demo.wav"
    if not os.path.exists(demo_path):
        # Generate on the fly
        sr = 16000
        duration = 3
        t = torch.linspace(0, duration, sr * duration)
        clean = 0.5 * torch.sin(2 * torch.pi * 440 * t).unsqueeze(0)
        noise = 0.2 * torch.randn(1, sr * duration)
        noisy = clean + noise
        torchaudio.save(demo_path, noisy, sr)
        
    return FileResponse(demo_path, filename="demo_sample.wav", media_type="audio/wav")
