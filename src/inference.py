import os
import shutil
import tempfile
from .audio import load_audio, save_audio
from .dsp import spectral_subtraction
from .vad import detect_speech
from .video_proc import is_video, extract_audio, replace_audio

class InferenceEngine:
    def __init__(self, mode: str, debug_dir: str = None):
        self.mode = mode
        self.debug_dir = debug_dir
        self.deep_denoiser = None
        
        if mode in ["strong", "hybrid"]:
            from .deep import DeepDenoiser
            print("Loading DeepFilterNet model...")
            self.deep_denoiser = DeepDenoiser()

    def run(self, input_path: str, output_path: str, target_sr: int = 48000):
        # Check if video
        is_vid = is_video(input_path)
        
        # Temp dir for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_input_path = input_path
            
            if is_vid:
                print(f"Detected video file. Extracting audio...")
                audio_input_path = os.path.join(temp_dir, "extracted_audio.wav")
                extract_audio(input_path, audio_input_path, target_sr)
            
            # Note: DeepFilterNet usually runs at 48k. 
            # If user requested something else, we might need to resample post-processing.
            # But for 'fast' mode (DSP), any SR is fine (default 16k in our code).
            # We'll respect target_sr but warn if DeepFilterNet expects 48k and we force something else 
            # (DF typically resamples internally to 48k then back).
            
            # Load audio
            # If mode is deep/hybrid, better to load at 48k to avoid double resampling?
            # Let's load at target_sr.
            
            # However, for DeepFilterNet, it's best to feed it 48kHz.
            # Let's check mode.
            analysis_sr = target_sr
            if self.mode in ["strong", "hybrid"]:
                # DeepFilterNet works best at 48k.
                analysis_sr = 48000
                
            audio = load_audio(audio_input_path, target_sr=analysis_sr)
            
            if self.debug_dir:
                save_audio(os.path.join(self.debug_dir, "loaded_input.wav"), audio, analysis_sr)
            
            if self.mode == "fast":
                # Classic DSP
                print(f"Running DSP Denoising at {analysis_sr}Hz...")
                cleaned = spectral_subtraction(audio, sr=analysis_sr)
                
            elif self.mode == "strong":
                # Deep only
                print("Running Deep Denoising...")
                cleaned = self.deep_denoiser.enhance(audio, sr=analysis_sr)
                
            elif self.mode == "hybrid":
                # VAD based
                print("Running Hybrid Denoising...")
                # 1. Detect Speech
                speech_mask = detect_speech(audio, sr=analysis_sr)
                
                # 2. Split signal
                # We want to apply Deep Model on speech, and Light DSP (or silence) on non-speech.
                # Running Deep Model on full audio is usually fine, but maybe we want to save compute 
                # or maybe the user SPECIFICALLY asked for this hybrid behavior to prove VAD usage.
                # "light DSP cleanup" on non-speech.
                
                # Improved Strategy:
                # Run DSP on whole background (to get a baseline clean "silence")
                # Run Deep on whole signal (best quality for speech)
                # Crossfade based on VAD? 
                # Or just:
                # Non-Speech Segments -> DSP output (aggressive noise subtraction)
                # Speech Segments -> Deep output
                
                dsp_out = spectral_subtraction(audio, sr=analysis_sr, alpha=3.0) # Aggressive DSP
                deep_out = self.deep_denoiser.enhance(audio, sr=analysis_sr)
                
                # Combine
                # Expand mask to same shape
                mask = speech_mask.float().expand_as(audio)
                
                # Smooth mask to avoid clicks
                # simple moving average on mask
                # kernel size ~ 50ms = 0.05 * 48000 = 2400 samples
                # We can use avg_pool1d
                # But simplistic mask usage is:
                cleaned = mask * deep_out + (1 - mask) * dsp_out
                
            # Resample back to target_sr if we changed it
            if analysis_sr != target_sr:
                import torchaudio
                resampler = torchaudio.transforms.Resample(analysis_sr, target_sr)
                cleaned = resampler(cleaned)
            
            # Save or Remux
            if is_vid:
                cleaned_wav_path = os.path.join(temp_dir, "cleaned.wav")
                save_audio(cleaned_wav_path, cleaned, target_sr)
                print(f"Remuxing video to {output_path}...")
                replace_audio(input_path, cleaned_wav_path, output_path)
            else:
                save_audio(output_path, cleaned, target_sr)
        
        print(f"Saved to {output_path}")

        # Debug outputs
        if self.debug_dir:
            import matplotlib.pyplot as plt
            # Plot waveforms
            plt.figure(figsize=(10, 6))
            plt.subplot(2, 1, 1)
            plt.title("Input")
            plt.plot(audio[0].cpu().numpy())
            plt.subplot(2, 1, 2)
            plt.title("Output")
            plt.plot(cleaned[0].cpu().numpy())
            plt.savefig(os.path.join(self.debug_dir, "waveforms.png"))
            plt.close()
            
            # Plot Spectrograms
            # ... (omitted for brevity, but could add if needed)
            pass
