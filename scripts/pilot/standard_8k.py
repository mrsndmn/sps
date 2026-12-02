"""Prepare or launch a paper-scale reproduction."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from orchestration.paper_reproduction import main

    from experiments.standard_8k import Standard8k

    main(Standard8k)
