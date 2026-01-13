import torch
from .dsp import stft

def detect_speech(waveform: torch.Tensor, sr: int = 16000, threshold_db: float = -30.0) -> torch.Tensor:
    """
    Detects speech segments using short-term energy.
    Returns a boolean mask per sample or per frame? 
    Let's return a boolean mask for the waveform samples (upsampled from frames).
    """
    n_fft = 1024
    hop_length = 512
    
    # Compute energy in frames
    spec = stft(waveform, n_fft=n_fft, hop_length=hop_length) # (C, F, T)
    mag = spec.abs()
    energy = torch.mean(mag**2, dim=-2) # (C, T)
    
    # Normalize energy to 0-1 or dB relative to max
    max_energy = torch.max(energy)
    if max_energy == 0:
        return torch.zeros_like(waveform, dtype=torch.bool)
        
    energy_db = 10 * torch.log10(energy + 1e-10)
    peak_db = 10 * torch.log10(max_energy + 1e-10)
    
    # Dynamic threshold: peak - range, or fixed absolute?
    # Simple relative threshold: -20dB from peak
    # Or absolute if we normalized audio? 
    # Let's use relative to peak for robustness.
    
    relative_threshold = peak_db + threshold_db
    vad_mask_frames = energy_db > relative_threshold # (C, T_frames)
    
    # Combine channels: if any channel has speech, it's speech
    vad_mask_frames = torch.any(vad_mask_frames, dim=0) # (T_frames)
    
    # Upsample mask to samples
    # T_frames = (L // hop) + 1 roughly.
    L = waveform.shape[-1]
    
    # Simple repeat
    vad_mask = torch.repeat_interleave(vad_mask_frames, hop_length)
    
    # Trim or pad to match L
    if vad_mask.shape[0] > L:
        vad_mask = vad_mask[:L]
    elif vad_mask.shape[0] < L:
        padding = torch.zeros(L - vad_mask.shape[0], dtype=torch.bool, device=waveform.device)
        vad_mask = torch.cat([vad_mask, padding])
        
    return vad_mask # (L)
