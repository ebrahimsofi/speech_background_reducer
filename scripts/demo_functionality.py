import torch
import torchaudio
import os
import subprocess
import sys

def main():
    print("--- 1. Generating Synthetic Noisy Audio ---")
    sr = 16000
    duration = 3 # seconds
    t = torch.linspace(0, duration, sr * duration)
    
    # Clean signal: 440Hz Sine Wave (Speech proxy)
    clean = 0.5 * torch.sin(2 * torch.pi * 440 * t).unsqueeze(0)
    
    # Noise: White noise
    noise = 0.2 * torch.randn(1, sr * duration)
    
    # Mix
    noisy = clean + noise
    
    os.makedirs("demo_output", exist_ok=True)
    in_path = "demo_output/noisy_input.wav"
    out_path = "demo_output/cleaned_output.wav"
    
    torchaudio.save(in_path, noisy, sr)
    print(f"Saved {in_path}")
    
    print("\n--- 2. Running Denoiser (Fast Mode) ---")
    # Using Fast mode to avoid DeepFilterNet dependency issues in this demo env
    cmd = [
        sys.executable, "-m", "speech_background_reducer",
        "--in", in_path,
        "--out", out_path,
        "--mode", "fast"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Error running denoiser:")
        print(result.stderr)
        return
    else:
        print(result.stdout)
        
    print("\n--- 3. Verifying Output ---")
    if not os.path.exists(out_path):
        print("Output file not found!")
        return
        
    cleaned, _ = torchaudio.load(out_path)
    
    # Simple check: Noise floor should be lower.
    # We can measure energy in silent parts? Sine wave is continuous.
    # Let's measure SNR improvement roughly?
    # Or just print that it ran successfully.
    
    print("Denoiser finished successfully.")
    print(f"Input shape: {noisy.shape}")
    print(f"Output shape: {cleaned.shape}")
    
    # Check energy reduction (since we did spectral subtraction, total energy might drop a bit due to noise removal)
    in_energy = noisy.pow(2).mean().item()
    out_energy = cleaned.pow(2).mean().item()
    print(f"Input Energy: {in_energy:.4f}")
    print(f"Output Energy: {out_energy:.4f}")
    
    print("\n--- Demo Complete ---")
    print("You can listen to generated files in 'demo_output/'")

if __name__ == "__main__":
    main()
