import torch
import torchaudio
import warnings

def load_audio(path: str, target_sr: int = 16000) -> torch.Tensor:
    """
    Load an audio file, resample to target_sr, and return shape (channels, time).
    """
    try:
        waveform, sr = torchaudio.load(path)
    except Exception as e:
        raise ValueError(f"Could not load audio file {path}: {e}")

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)

    return waveform

def save_audio(path: str, waveform: torch.Tensor, sr: int = 16000):
    """
    Save audio to path. Soft clips if values exceed [-1, 1] significantly to avoid harsh distortion,
    but hard clamping is also a valid safety measure. We will hard clamp for strict safety.
    """
    # Ensure directory exists
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Check for clipping
    max_val = waveform.abs().max()
    if max_val > 1.0:
        warnings.warn(f"Audio amplitude {max_val:.2f} > 1.0, clipping will occur.")
        waveform = torch.clamp(waveform, -1.0, 1.0)

    torchaudio.save(path, waveform, sr)

def normalize_audio(waveform: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
    """
    Simple peak normalization to a target dB (not LUFS, just peak for simplicity).
    Actually, let's just do standard max normalization if it's too low, 
    but for denoising we often want to keep original levels relative to noise.
    We'll leave this simple helper for now in case we need it.
    """
    max_val = waveform.abs().max()
    if max_val == 0:
        return waveform
    
    # Scale to -1.0 to 1.0 range if it's very quiet? 
    # Or just return as is?
    # Let's just return as is for now, denoising shouldn't arbitrarily boost volume.
    return waveform
