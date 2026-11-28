
import os
import sys
import time
import subprocess
from urllib.request import urlopen

# Start FastAPI backend
api = subprocess.Popen([
    sys.executable,
    "-m", "uvicorn",
    "src.api:app",
    "--host", "127.0.0.1",
    "--port", "8000"
])

streamlit = None

try:
    # Wait for backend to become ready
    for attempt in range(180):
        if api.poll() is not None:
            raise RuntimeError("FastAPI startup timed out after 180 seconds.")

        try:
            with urlopen("http://127.0.0.1:8000/health", timeout=2):
                print("FastAPI backend is ready!")
                break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError("FastAPI startup timed out.")

    # Start Streamlit frontend
    port = os.environ.get("PORT", "8501")

    streamlit = subprocess.Popen([
        sys.executable,
        "-m", "streamlit",
        "run", "app.py",
        "--server.address", "0.0.0.0",
        "--server.port", port,
        "--server.headless", "true"
    ])

    print(f"Streamlit running on port {port}")

    while streamlit.poll() is None:
        if api.poll() is not None:
            raise RuntimeError("FastAPI backend stopped unexpectedly.")
        time.sleep(1)

finally:
    if streamlit and streamlit.poll() is None:
        streamlit.terminate()

    if api.poll() is None:
        api.terminate()
