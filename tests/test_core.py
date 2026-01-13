import torch
import pytest
import os
import shutil
from src.dsp import stft, istft, spectral_subtraction
from src.audio import save_audio, load_audio
from src.inference import InferenceEngine

@pytest.fixture
def tmp_dir():
    path = "tmp_test_dir"
    os.makedirs(path, exist_ok=True)
    yield path
    shutil.rmtree(path)

def test_stft_istft_reconstruction():
    # 1. Generate random signal
    x = torch.randn(1, 16000)
    
    # 2. STFT -> ISTFT
    spec = stft(x)
    x_rec = istft(spec, length=x.shape[-1])
    
    # 3. Check error
    # COLA constraint might not be perfect with default Hann and hopping, but should be close.
    # Actually, default torch stft/istft with centered=True (default) and Hann window is reconstructible 
    # if NOLA is met. 512 hop and 1024 win meets NOLA.
    # However, window modulation might need division by window sum if not handled by torch.istft default?
    # Torch defaults handling is usually good.
    
    error = torch.mean((x - x_rec)**2)
    assert error < 1e-5, f"Reconstruction error too high: {error}"

def test_stereo_handling():
    # Stereo input
    x = torch.randn(2, 16000)
    spec = stft(x)
    assert spec.shape[0] == 2
    
    # Spec sub should handle stereo
    out = spectral_subtraction(x)
    assert out.shape == (2, 16000)

def test_clipping_prevention(tmp_dir):
    # Create high amplitude signal
    x = torch.randn(1, 1000) * 10.0
    out_path = os.path.join(tmp_dir, "clipped.wav")
    
    # Save (should warn and clamp)
    with pytest.warns(UserWarning, match="clipping"):
        save_audio(out_path, x)
        
    # Load back and check range
    y = load_audio(out_path)
    assert y.min() >= -1.01
    assert y.max() <= 1.01

def test_deterministic_output(tmp_dir):
    torch.manual_seed(42)
    x = torch.randn(1, 16000)
    
    torch.manual_seed(42)  # Reset for reproducibility if alg is stochastic 
    # (Spec sub estimates noise from 'lowest energy', which is deterministic for same input)
    
    out1 = spectral_subtraction(x)
    out2 = spectral_subtraction(x)
    
    assert torch.allclose(out1, out2)

def test_short_audio():
    # Shorter than one FFT frame
    x = torch.randn(1, 100)
    # STFT needs at least one frame usually, padding handles it?
    # Torch stft with center=True pads input.
    try:
        out = spectral_subtraction(x)
        assert out.shape[-1] == 100
    except Exception as e:
        pytest.fail(f"Failed on short audio: {e}")

def test_resampling(tmp_dir):
    # Create a 48k file
    orig_sr = 44100
    x = torch.randn(1, orig_sr) # 1 sec
    path = os.path.join(tmp_dir, "44k.wav")
    import torchaudio
    torchaudio.save(path, x, orig_sr)
    
    # Load with target 16k
    y = load_audio(path, target_sr=16000)
    assert y.shape[-1] == 16000
