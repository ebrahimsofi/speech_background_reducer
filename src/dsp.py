import torch
import torch.nn.functional as F

def stft(waveform: torch.Tensor, n_fft: int = 1024, hop_length: int = 512) -> torch.Tensor:
    """
    Compute STFT. Returns complex tensor.
    waveform: (C, T) or (T)
    """
    window = torch.hann_window(n_fft).to(waveform.device)
    return torch.stft(waveform, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, return_complex=True)

def istft(spec: torch.Tensor, n_fft: int = 1024, hop_length: int = 512, length: int = None) -> torch.Tensor:
    """
    Compute Inverse STFT.
    """
    window = torch.hann_window(n_fft).to(spec.device)
    return torch.istft(spec, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, length=length)

def high_pass_filter(spec: torch.Tensor, sr: int = 16000, cutoff_hz: float = 80.0, n_fft: int = 1024) -> torch.Tensor:
    """
    Apply a hard high-pass filter in the frequency domain.
    """
    # spec: (C, Freq, Time) complex
    n_freq_bins = spec.shape[-2]
    # Bin resolution = sr / n_fft. Wait, n_fft corresponds to sr.
    # Freq bins go from 0 to sr/2.
    # bin_width = (sr/2) / (n_freq_bins - 1)
    # Actually bin_i corresponds to freq = i * sr / n_fft
    
    cutoff_bin = int(cutoff_hz * n_fft / sr)
    
    # Create mask
    mask = torch.ones_like(spec.real)
    if cutoff_bin > 0:
        # Zero out below cutoff
        mask[..., :cutoff_bin, :] = 0.0
    
    return spec * mask

def spectral_subtraction(waveform: torch.Tensor, sr: int = 16000, alpha: float = 2.0, beta: float = 0.02) -> torch.Tensor:
    """
    Basic spectral subtraction.
    alpha: subtraction factor (over-subtraction to kill noise)
    beta: spectral floor (to reduce musical noise)
    """
    n_fft = 1024
    hop_length = 512
    
    # 1. STFT
    spec = stft(waveform, n_fft=n_fft, hop_length=hop_length) # (C, F, T)
    mag = spec.abs()
    phase = spec.angle()
    
    # 2. Estimate noise profile (simple: assume first 0.1s is noise or lowest 10% energy frames)
    # Let's use lowest energy frames as it's more robust than assuming silence at start.
    frame_energies = torch.sum(mag**2, dim=-2) # (C, T)
    
    # Find quietest frames (e.g., bottom 10%)
    num_frames = frame_energies.shape[-1]
    num_noise_frames = max(1, int(0.1 * num_frames))
    
    # Per channel noise estimation
    noise_profiles = []
    for ch in range(waveform.shape[0]):
        values, indices = torch.topk(frame_energies[ch], k=num_noise_frames, largest=False)
        # indices are time indices of quietest frames
        noise_mag_frames = mag[ch, :, indices] # (F, num_noise_frames)
        noise_profile = torch.mean(noise_mag_frames, dim=1, keepdim=True) # (F, 1)
        noise_profiles.append(noise_profile)
    
    noise_profile = torch.stack(noise_profiles) # (C, F, 1)
    
    # 3. Smoothed Subtraction
    # mag_sub = mag - alpha * noise_profile
    # But we want to smooth the noise profile or the signal to avoid musical noise.
    # We will just do direct subtraction with floor.
    
    mag_sub = mag - (alpha * noise_profile)
    
    # 4. Spectral Floor
    spectral_floor = beta * noise_profile
    mag_clean = torch.maximum(mag_sub, spectral_floor)
    
    # 5. Reconstruct
    spec_clean = torch.polar(mag_clean, phase)
    
    # 6. High Pass
    spec_clean = high_pass_filter(spec_clean, sr=sr, cutoff_hz=80.0, n_fft=n_fft)
    
    waveform_clean = istft(spec_clean, n_fft=n_fft, hop_length=hop_length, length=waveform.shape[-1])
    
    return waveform_clean
