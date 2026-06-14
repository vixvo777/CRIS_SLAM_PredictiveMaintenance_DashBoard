"""
LocoIntel — run_api.py
Run this from the project root:
    python run_api.py

This fixes the ModuleNotFoundError by setting the correct Python path
before uvicorn starts, so all imports (config, etl, core, models, api) work.
"""

import sys
import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
# Add project root to Python path
ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = ROOT  
sys.path.insert(0, ROOT)

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8080,   
        reload=True,
        reload_dirs=[ROOT],
    )
