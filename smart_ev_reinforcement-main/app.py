"""Smart EV-RL application entry point.

Run:
    python app.py
Then open http://127.0.0.1:8000
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
