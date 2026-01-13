import argparse
import os
import random
import glob
import torch
import torchaudio
import csv
import sys

def snr_mixer(clean, noise, snr):
    # clean: (C, T)
    # noise: (C, T)
    
    # Calculate energy
    clean_rms = clean.norm(p=2) / (clean.numel()**0.5)
    noise_rms = noise.norm(p=2) / (noise.numel()**0.5)
    
    desired_noise_rms = clean_rms / (10**(snr/20))
    
    # Scale noise
    scaled_noise = noise * (desired_noise_rms / (noise_rms + 1e-9))
    
    # Mix
    mixture = clean + scaled_noise
    
    # Clip protection (renormalize if needed)
    max_val = mixture.abs().max()
    if max_val > 1.0:
        mixture = mixture / max_val
        clean = clean / max_val
    
    return mixture, clean

def main():
    parser = argparse.ArgumentParser(description="Create noisy mixtures")
    parser.add_argument("--clean_dir", required=True)
    parser.add_argument("--noise_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--count", type=int, default=10, help="Number of files to generate per split")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    clean_files = sorted(glob.glob(os.path.join(args.clean_dir, "**/*.wav"), recursive=True))
    noise_files = sorted(glob.glob(os.path.join(args.noise_dir, "**/*.wav"), recursive=True))
    
    if not clean_files:
        print("No clean files found", file=sys.stderr)
        return
    if not noise_files:
        print("No noise files found", file=sys.stderr)
        return
        
    snr_levels = [-5, 0, 5, 10]
    splits = ["train", "val", "test"]
    split_counts = {"train": int(args.count * 0.8), "val": int(args.count * 0.1), "test": int(args.count * 0.1)}
    
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    
    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["mix_path", "clean_path", "snr", "split"])
        
        for split, count in split_counts.items():
            split_dir = os.path.join(args.out_dir, split)
            os.makedirs(split_dir, exist_ok=True)
            
            for i in range(count):
                c_path = random.choice(clean_files)
                n_path = random.choice(noise_files)
                snr = random.choice(snr_levels)
                
                # Load
                clean, sr = torchaudio.load(c_path)
                noise, _ = torchaudio.load(n_path)
                
                # Truncate to min length or loop noise? 
                # Let's truncate to clean length.
                if noise.shape[1] < clean.shape[1]:
                    # Repeat noise
                    repeats = 1 + clean.shape[1] // noise.shape[1]
                    noise = noise.repeat(1, repeats)
                
                noise = noise[:, :clean.shape[1]]
                
                # Resample noise if sr mismatch (assuming noise matches clean usually, but safer to check)
                # skipping for simplicity, assuming user provides matching SR or torchaudio handles resample on load if we built a better loader.
                
                mix, clean_ref = snr_mixer(clean, noise, snr)
                
                # Save
                mix_filename = f"{i}_{snr}dB.wav"
                mix_path = os.path.join(split_dir, mix_filename)
                clean_ref_path = os.path.join(split_dir, f"{i}_clean.wav")
                
                torchaudio.save(mix_path, mix, sr)
                torchaudio.save(clean_ref_path, clean_ref, sr)
                
                writer.writerow([os.path.abspath(mix_path), os.path.abspath(clean_ref_path), snr, split])
                
    print(f"Generated manifest at {manifest_path}")

if __name__ == "__main__":
    main()
