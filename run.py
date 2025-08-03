#!/usr/bin/env python3
"""
Startup script for Face Recognition Attendance System
Optimized for MacBook M2 Pro
"""

import subprocess
import sys
import os
import time
import signal
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

def setup_directories():
    """Create necessary directories"""
    directories = ["data", "models"]
    for dir_name in directories:
        Path(dir_name).mkdir(exist_ok=True)
    print("📁 Directories created")

def start_backend():
    """Start FastAPI backend"""
    print("🚀 Starting backend server...")
    return subprocess.Popen([
        sys.executable, "-m", "uvicorn", "main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload"
    ])

def start_frontend():
    """Start Streamlit frontend"""
    print("🎨 Starting frontend...")
    env = os.environ.copy()
    env["STREAMLIT_SERVER_PORT"] = "8501"
    env["STREAMLIT_SERVER_ADDRESS"] = "0.0.0.0"
    
    return subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0"
    ], env=env)

def main():
    """Main startup function"""
    print("🎯 Face Recognition Attendance System")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        sys.exit(1)
    
    # Setup
    try:
        install_requirements()
        setup_directories()
    except subprocess.CalledProcessError as e:
        print(f"❌ Setup failed: {e}")
        sys.exit(1)
    
    # Start services
    backend_process = None
    frontend_process = None
    
    try:
        # Start backend
        backend_process = start_backend()
        time.sleep(3)  # Wait for backend to start
        
        # Check if backend started successfully
        if backend_process.poll() is not None:
            print("❌ Backend failed to start")
            sys.exit(1)
        
        # Start frontend
        frontend_process = start_frontend()
        time.sleep(2)
        
        print("\n✅ System started successfully!")
        print("🌐 Backend API: http://localhost:8000")
        print("🎨 Frontend UI: http://localhost:8501")
        print("📚 API Docs: http://localhost:8000/docs")
        print("\n⚡ Optimized for MacBook M2 Pro")
        print("🔐 Anti-spoofing protection active")
        print("\nPress Ctrl+C to stop")
        
        # Wait for processes
        while True:
            if backend_process.poll() is not None:
                print("❌ Backend crashed")
                break
            if frontend_process.poll() is not None:
                print("❌ Frontend crashed")
                break
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
    
    finally:
        # Cleanup
        if backend_process:
            backend_process.terminate()
            backend_process.wait()
        if frontend_process:
            frontend_process.terminate()
            frontend_process.wait()
        print("✅ Shutdown complete")

if __name__ == "__main__":
    main()