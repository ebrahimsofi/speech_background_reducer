import argparse
import os
import csv
import torch
import torchaudio
import sys

# Hack to import src modules from scripts
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.inference import InferenceEngine

def compute_snr(est, ref):
    # est, ref: (C, T)
    noise = est - ref
    s_pow = ref.pow(2).mean()
    n_pow = noise.pow(2).mean() + 1e-9
    snr = 10 * torch.log10(s_pow / n_pow)
    return snr.item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out_csv", default="results.csv")
    parser.add_argument("--mode", required=True)
    parser.add_argument("--deep_model", default=None) # if custom path needed
    args = parser.parse_args()
    
    # Initialize Engine
    engine = InferenceEngine(mode=args.mode)
    
    results = []
    
    with open(args.manifest, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] != "test":
                continue
                
            mix_path = row["mix_path"]
            clean_path = row["clean_path"]
            
            # Run inference
            # Temp output
            out_path = mix_path.replace(".wav", f"_{args.mode}_out.wav")
            engine.run(mix_path, out_path)
            
            # Eval
            est, _ = torchaudio.load(out_path)
            ref, _ = torchaudio.load(clean_path)
            mix, _ = torchaudio.load(mix_path)
            
            # Ensure lengths match (inference might strict resample/save)
            min_len = min(est.shape[1], ref.shape[1])
            est = est[:, :min_len]
            ref = ref[:, :min_len]
            mix = mix[:, :min_len]
             
            # Metrics
            base_snr = compute_snr(mix, ref)
            imp_snr = compute_snr(est, ref)
            improvement = imp_snr - base_snr
            
            results.append({
                "file": os.path.basename(mix_path),
                "snr_in": row["snr"],
                "base_snr": base_snr,
                "imp_snr": imp_snr,
                "improvement": improvement
            })
            
            # Cleanup
            if os.path.exists(out_path):
                os.remove(out_path)
                
    # Save results
    keys = results[0].keys()
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
        
    print(f"Saved results to {args.out_csv}")
    
    # Print average improvement
    avg_imp = sum(r["improvement"] for r in results) / len(results)
    print(f"Average SNR Improvement: {avg_imp:.2f} dB")

if __name__ == "__main__":
    main()
