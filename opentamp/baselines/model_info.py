#
#   Utility to extract model info and hyperparams from saved baseline models
#

import os
import sys
import zipfile
import json
from sb3_contrib import RecurrentPPO

def extract_sb3_model_info(model_path):
    extracted_info = {}
    
    try:
        with zipfile.ZipFile(model_path, 'r') as archive:
            if 'data' in archive.namelist():
                with archive.open('data') as data_file:
                    data = json.load(data_file)
                    extracted_info['training_hyperparameters'] = data
            
            if 'system_info.txt' in archive.namelist():
                with archive.open('system_info.txt') as system_info_file:
                    extracted_info['system_info'] = system_info_file.read().decode('utf-8')
        
        return extracted_info
    except Exception as e:
        print(f"Error extracting model info: {e}")
        return None

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 model_info.py [path/to/model.zip]")
        sys.exit(1)

    model = RecurrentPPO.load(sys.argv[1], print_system_info=True)
    print("\n\n\n")
    print(json.dumps(extract_sb3_model_info(sys.argv[1]), indent=4))