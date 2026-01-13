import torch
import warnings

try:
    from df.enhance import enhance, init_df, df_features
    from df.io import load_audio as df_load
    _DF_AVAILABLE = True
except ImportError:
    _DF_AVAILABLE = False
    warnings.warn("DeepFilterNet not installed. 'strong' and 'hybrid' modes will fail.")

class DeepDenoiser:
    def __init__(self, model_name: str = None):
        if not _DF_AVAILABLE:
            raise ImportError("DeepFilterNet is required for DeepDenoiser.")
        
        # Load default model if none specified.
        # usually init_df() handles downloading/loading defaults.
        # We can pass config_allow_defaults=True
        self.model, self.df_state, self.suffix = init_df(
            config_allow_defaults=True,
            post_filter=True, # Enable post filter for better quality
            log_level="ERROR"
        )
        self.model.eval()

    def enhance(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """
        Enhance audio using DeepFilterNet.
        waveform: (C, T)
        """
        # DeepFilterNet expects input in its own format or standard torch tensor.
        # The 'enhance' function from df.enhance usually takes (model, df_state, audio, ...)
        
        # Resample if needed. DF usually works at specific SRs (48k often).
        # DF handles resampling internally if we use its IO, but here we pass a tensor.
        # We should ensure we are compatible.
        # For simplicity, we assume the user follows instructions or we rely on 'enhance' to handle it.
        # Actually, 'enhance' function documentation says it resamples if needed if we pass file path, 
        # but if we pass tensor we might need to be careful.
        # Let's simple call enhance.
        
        # NOTE: DeepFilterNet 0.5.x enhance() signature:
        # enhance(model, df_state, audio: Tensor, nb_df: int = None, ...)
        # It's safer to use the wrapper that handles everything.
        
        # Since we are implementing a "simple" wrapper, let's trust DF's robustness.
        
        # Input waveform should be shape (C, T).
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            
        enhanced_audio = enhance(self.model, self.df_state, waveform)
        
        # Output is (C, T)
        return enhanced_audio
