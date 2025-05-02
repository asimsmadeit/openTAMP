#!/usr/bin/env python3
"""
Simple script to load a pickle file and enter a breakpoint for inspection.
Usage: python -m opentamp.minimal_tamp.load_pkl path/to/file.pkl
"""

import pickle
import argparse
import os
import sys
import numpy as np
import torch

def load_and_inspect_pkl(file_path):
    """
    Load a pickle file and enter a breakpoint for inspection.
    
    Args:
        file_path: Path to the pickle file to load
    """
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' does not exist.")
        return
    
    try:
        print(f"Loading pickle file: {file_path}")
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        # Print basic info about the loaded data
        print("\nData loaded successfully.")
        print(f"Type: {type(data)}")
        
        if isinstance(data, dict):
            print("\nDictionary keys:")
            for key in data.keys():
                value = data[key]
                if isinstance(value, (np.ndarray, torch.Tensor)):
                    shape_info = f"shape={value.shape}"
                    if isinstance(value, np.ndarray):
                        dtype_info = f"dtype={value.dtype}"
                    else:  # torch.Tensor
                        dtype_info = f"dtype={value.dtype}"
                    print(f"  {key}: {type(value).__name__}, {shape_info}, {dtype_info}")
                else:
                    print(f"  {key}: {type(value).__name__}")
        
        elif isinstance(data, list):
            print(f"\nList with {len(data)} items")
            if len(data) > 0:
                print(f"First item type: {type(data[0])}")
                if isinstance(data[0], (np.ndarray, torch.Tensor)):
                    print(f"First item shape: {data[0].shape}")
        
        elif isinstance(data, (np.ndarray, torch.Tensor)):
            print(f"\nArray/Tensor shape: {data.shape}")
            print(f"Data type: {data.dtype}")
            if len(data) > 0:
                print(f"Min value: {data.min()}")
                print(f"Max value: {data.max()}")
                print(f"Mean value: {data.mean()}")
        
        print("\nEntering breakpoint. Use 'data' to access the loaded data.")
        print("Type 'exit()' or 'quit()' to exit.")
        breakpoint()
        
    except Exception as e:
        print(f"Error loading file: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load a pickle file and enter a breakpoint for inspection")
    parser.add_argument("file_path", help="Path to the pickle file to load")
    
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
        
    args = parser.parse_args()
    load_and_inspect_pkl(args.file_path) 