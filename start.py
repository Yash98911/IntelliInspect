import os
import sys
import time
import subprocess

# Get Render's assigned port
port = os.environ.get("PORT", "8501")

# Start Streamlit frontend FIRST
streamlit = subprocess.Popen([
    sys.executable,
    "-m", "streamlit",
    "run", "app.py",
    "--server.address", "0.0.0.0",
    "--server.port", port,
    "--server.headless", "true"
])

print(f"Streamlit starting on port {port}...")

# Give Streamlit time to bind to Render's port
time.sleep(5)

if streamlit.poll() is not None:
    raise RuntimeError("Streamlit failed to start.")

# Start FastAPI backend in the background
api = subprocess.Popen([
    sys.executable,
    "-m", "uvicorn",
    "src.api:app",
    "--host", "127.0.0.1",
    "--port", "8000"
])

print("FastAPI backend starting on port 8000...")

try:
    while True:
        if streamlit.poll() is not None:
            raise RuntimeError("Streamlit stopped unexpectedly.")

        if api.poll() is not None:
            raise RuntimeError("FastAPI backend stopped unexpectedly.")

        time.sleep(2)

finally:
    if streamlit.poll() is None:
        streamlit.terminate()

    if api.poll() is None:
        api.terminate()