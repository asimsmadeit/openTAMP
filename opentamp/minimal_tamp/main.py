import argparse
import importlib
import sys
import os

from opentamp.minimal_tamp.core.orchestrator import TAMPOrchestrator
from opentamp.minimal_tamp.core.experiment import ExperimentSuite

def load_suite(suite_path: str) -> ExperimentSuite:
    """Load an experiment suite from a python module path."""
    try:
        module = importlib.import_module(suite_path)
        if not hasattr(module, 'get_suite'):
             raise ValueError(f"Module {suite_path} must define get_suite()")
        return module.get_suite()
    except ImportError as e1:
        # Try appending 'opentamp.minimal_tamp.experiments.' prefix
        try:
            full_path = f"opentamp.minimal_tamp.experiments.{suite_path}"
            module = importlib.import_module(full_path)
            return module.get_suite()
        except ImportError as e2:
            print(f"Error loading suite {suite_path}: {e1}")
            print(f"Error loading suite {full_path}: {e2}")
            raise e2

def main():
    parser = argparse.ArgumentParser(description='Run TAMP Experiment Suite')
    parser.add_argument('--suite', type=str, required=True, help='Name of the experiment suite module (e.g. debug_suite)')
    args = parser.parse_args()
    
    # Load the suite
    try:
        suite = load_suite(args.suite)
    except Exception as e:
        print(f"Failed to load suite: {e}")
        sys.exit(1)
        
    print(f"Loaded suite: {suite.name} with {len(suite.configs)} experiments.")
    
    # Run each experiment
    for i, config in enumerate(suite):
        print(f"\n{'='*50}")
        print(f"Running Experiment {i+1}/{len(suite)}: {config.trial_name}")
        print(f"{'='*50}\n")
        
        orchestrator = TAMPOrchestrator(config)
        
        try:
            orchestrator.setup()
            
            if config.mode == "planning":
                orchestrator.run_planning_phase()
            elif config.mode == "full":
                orchestrator.run_full_phase()
            else:
                print(f"Unknown mode: {config.mode}")
                
        except Exception as e:
            print(f"Experiment failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            orchestrator.cleanup()
            
    print("\nSuite execution complete.")

if __name__ == "__main__":
    main()
