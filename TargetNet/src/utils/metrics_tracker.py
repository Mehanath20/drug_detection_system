import json
import time
import threading
from pathlib import Path
from loguru import logger
import psutil

class MetricsTracker:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, output_dir=None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(MetricsTracker, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, output_dir: Path = None):
        if self._initialized:
            return
        self.output_dir = output_dir if output_dir else Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.status_file = self.output_dir / "pipeline_status.json"
        
        self.state = {
            "stage": "Initializing",
            "progress": 0.0,
            "details": "",
            "metrics": {},
            "live_events": {},
            "system": {
                "cpu": [],
                "ram": [],
                "time": []
            }
        }
        self.start_time = time.time()
        self._save_state()
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_system, daemon=True)
        self._monitor_thread.start()
        self._initialized = True

    def _save_state(self):
        with self._lock:
            try:
                # Write to temp file first for atomic updating
                tmp_file = self.status_file.with_suffix(".tmp")
                with open(tmp_file, "w") as f:
                    json.dump(self.state, f)
                tmp_file.replace(self.status_file)
            except Exception as e:
                pass # Ignore write errors that might be caused by concurrent read

    def _monitor_system(self):
        while self._monitoring:
            with self._lock:
                self.state["system"]["cpu"].append(psutil.cpu_percent())
                self.state["system"]["ram"].append(psutil.virtual_memory().percent)
                self.state["system"]["time"].append(time.time() - self.start_time)
                
                # Keep latest 600 points (approx 10 minutes at 1s intervals)
                if len(self.state["system"]["cpu"]) > 600:
                    self.state["system"]["cpu"] = self.state["system"]["cpu"][-600:]
                    self.state["system"]["ram"] = self.state["system"]["ram"][-600:]
                    self.state["system"]["time"] = self.state["system"]["time"][-600:]
            self._save_state()
            time.sleep(1.0)
            
    def stop_monitoring(self):
        self._monitoring = False

    def update_stage(self, stage: str, progress: float, details: str = ""):
        with self._lock:
            self.state["stage"] = stage
            self.state["progress"] = progress
            self.state["details"] = details
        self._save_state()

    def log_metric(self, key: str, value: any):
        with self._lock:
            self.state["metrics"][key] = value
        self._save_state()

    def emit_live_event(self, category: str, event_data: dict):
        """Append a data point for real-time live charts like Docking"""
        with self._lock:
            if category not in self.state["live_events"]:
                self.state["live_events"][category] = []
            self.state["live_events"][category].append(event_data)
        self._save_state()

def get_tracker(output_dir=None):
    return MetricsTracker(output_dir)
