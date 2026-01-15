import os
import json
from datetime import datetime

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
ALERTS_FILE = os.path.join(PROJECT_ROOT, "data/outputs/alerts.log")

class Notifier:
    def __init__(self):
        os.makedirs(os.path.dirname(ALERTS_FILE), exist_ok=True)
    
    def log_alert(self, message, level="WARNING", metadata=None):
        timestamp = datetime.now().isoformat()
        alert_entry = {
            "timestamp": timestamp,
            "level": level,
            "message": message,
            "metadata": metadata or {}
        }
        
        # 1. Write to log file (for Dashboard)
        with open(ALERTS_FILE, 'a') as f:
            f.write(json.dumps(alert_entry) + "\n")
            
        # 2. Trigger External Notifications
        if level == "CRITICAL":
            self.send_sms(message)
            self.send_email(message)
            
    def send_sms(self, message):
        # Placeholder for Twilio or other SMS APIs
        print(f"[SMS SENT]: {message}")
        pass

    def send_email(self, message):
        # Placeholder for SMTP
        print(f"[EMAIL SENT]: {message}")
        pass
