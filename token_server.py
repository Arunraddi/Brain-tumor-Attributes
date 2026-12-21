#!/usr/bin/env python3
"""
Startup script for the Clinical Report Assistant with PDF support
This script starts both the PDF server and the voice agent
"""

import subprocess
import sys
import time
import os
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = ['flask', 'flask-cors', 'PyPDF2', 'livekit', 'openai']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print()
        print("📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    return True

def start_pdf_server():
    """Start the PDF server"""
    print("🌐 Starting PDF server...")
    try:
        # Start the Flask server
        process = subprocess.Popen([sys.executable, 'pdf_server.py'])
        print("⏳ Waiting for PDF server health check...")

        for _ in range(15):
            if process.poll() is not None:
                print("❌ PDF server exited unexpectedly (check errors above).")
                return None

            try:
                with urlopen('http://localhost:8000/health', timeout=1):
                    print("✅ PDF server started on http://localhost:8000")
                    return process
            except URLError:
                time.sleep(1)

        print("❌ PDF server did not become healthy in time.")
        process.terminate()
        return None
    except Exception as e:
        print(f"❌ Failed to start PDF server: {e}")
        return None

def start_voice_agent():
    """Start the voice agent"""
    print("🎤 Starting voice agent...")
    try:
        # Start the voice agent
        process = subprocess.Popen([sys.executable, 'agent.py'])
        print("✅ Voice agent started")
        return process
    except Exception as e:
        print(f"❌ Failed to start voice agent: {e}")
        return None

def main():
    print("🏥 Clinical Report Assistant - Startup")
    print("=" * 50)
    print()
    
    # Check dependencies
    if not check_dependencies():
        print("❌ Please install missing dependencies and try again")
        return
    
    # Ensure context directory exists
    Path("context").mkdir(exist_ok=True)
    print("📁 Context directory ready")
    
    # Start services
    print()
    print("🚀 Starting services...")
    print()
    print("⚠️  IMPORTANT: Use the Flask-based PDF server for proper file uploads!")
    print("   The basic HTTP server doesn't handle POST requests correctly.")
    print()
    
    # Start PDF server (Flask-based)
    pdf_process = start_pdf_server()
    if not pdf_process:
        print("\n💡 Common fix: close any existing server on port 8000 and retry.")
        return

    # Start voice agent
    agent_process = start_voice_agent()
    if not agent_process:
        pdf_process.terminate()
        return
    
    print()
    print("=" * 50)
    print("🎉 Clinical Report Assistant is ready!")
    print("=" * 50)
    print()
    print("📋 Next steps:")
    print("1. Open your browser and go to: http://localhost:8000")
    print("2. Upload your clinical report PDFs")
    print("3. Click 'Connect to Assistant' to start voice interaction")
    print("4. Ask questions about your reports!")
    print()
    print("💡 Example questions:")
    print("   - 'What do my lab results mean?'")
    print("   - 'Are there any concerning values in my blood work?'")
    print("   - 'Can you explain my MRI findings?'")
    print()
    print("🛑 Press Ctrl+C to stop all services")
    print()
    
    try:
        # Keep the script running
        while True:
            if pdf_process.poll() is not None:
                print("\n❌ PDF server stopped unexpectedly. Upload endpoints are unavailable.")
                break
            if agent_process.poll() is not None:
                print("\n❌ Voice agent stopped unexpectedly.")
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        print("🛑 Shutting down services...")
    finally:
        if pdf_process and pdf_process.poll() is None:
            pdf_process.terminate()
        if agent_process and agent_process.poll() is None:
            agent_process.terminate()
        print("✅ Clinical Report Assistant stopped")

if __name__ == "__main__":
    main()
