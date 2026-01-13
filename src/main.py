import argparse
import sys
import torch
import os
from .inference import InferenceEngine

def main():
    parser = argparse.ArgumentParser(description="Speech Background Noise Reducer")
    
    parser.add_argument("--in_file", dest="input_path", required=True, help="Input wav file")
    parser.add_argument("--out_file", dest="output_path", required=True, help="Output wav file")
    parser.add_argument("--mode", choices=["fast", "strong", "hybrid"], required=True, help="Denoising mode")
    parser.add_argument("--debug_dir", help="Directory to save debug artifacts", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--target_sr", type=int, default=16000, help="Target sampling rate")
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    
    # Ensure debug dir exists if specified
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)
    
    print(f"Starting Denoise: Mode={args.mode}, Input={args.input_path}")
    
    engine = InferenceEngine(mode=args.mode, debug_dir=args.debug_dir)
    try:
        engine.run(args.input_path, args.output_path, target_sr=args.target_sr)
        print("Done.")
    except Exception as e:
        print(f"Error processing file: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
