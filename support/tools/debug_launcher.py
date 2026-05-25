
import sys
import os
import subprocess
import time
from pathlib import Path

def debug_launch():
    print("=== Debug Launcher Started ===")
    
    # 1. Determine paths (Same logic as TrainThread)
    current_file_path = Path(__file__).resolve()
    # Assume this file is at Project Root for simplicity of testing, 
    # but let's emulate TrainThread's relative lookup to be sure
    # In TrainThread: project_root = current_file_path.parents[3] (from yolov8/gui/threads/train_thread.py)
    # Here config is root.
    project_root = current_file_path.parent
    
    script_path = project_root / 'yolov8' / 'core' / 'train.py'
    subprocess_cwd = project_root / 'yolov8'
    
    print(f"Project Root: {project_root}")
    print(f"Script Path: {script_path}")
    print(f"CWD: {subprocess_cwd}")
    
    if not script_path.exists():
        print("ERROR: Script path does not exist!")
        return

    cmd = [sys.executable, str(script_path)]
    print(f"Command: {cmd}")
    
    # 2. Prepare Environment
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = str(project_root) + os.pathsep + env["PYTHONPATH"]
    else:
        env["PYTHONPATH"] = str(project_root)
        
    print("Environment prepared. Starting subprocess...")
    
    try:
        process = subprocess.Popen(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True, 
            bufsize=1, 
            encoding='utf-8', 
            env=env,
            cwd=str(subprocess_cwd)
        )
        
        print("Subprocess started. PID:", process.pid)
        print("Reading output...")
        print("-" * 20)
        
        while True:
            char = process.stdout.read(1)
            if not char and process.poll() is not None:
                break
            if char:
                sys.stdout.write(char)
                sys.stdout.flush()
                
        print("-" * 20)
        print("Subprocess finished. Return code:", process.poll())
        
    except Exception as e:
        print(f"EXCEPTION: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_launch()
