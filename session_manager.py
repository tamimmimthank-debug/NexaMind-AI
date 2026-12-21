
import json
import uuid
from pathlib import Path
from datetime import datetime


class NexaMindSessionManager:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "sessions.json"
        self.sessions = self.load_data()

    def load_data(self):
        if not self.file_path.exists():
            return {}

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def save_data(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(
                self.sessions,
                file,
                ensure_ascii=False,
                indent=4
            )

    def create_session(self, title="নতুন চ্যাট"):
        session_id = str(uuid.uuid4())

        self.sessions[session_id] = {
            "id": session_id,
            "title": title,
            "messages": [],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat()
        }

        self.save_data()
        return session_id

    def add_message(self, session_id, role, content):
        session = self.sessions.get(session_id)

        if session is None:
            return False

        if role not in ("user", "assistant", "system"):
            return False

        if not isinstance(content, str) or not content.strip():
            return False

        message = {
            "role": role,
            "content": content.strip(),
            "created_at": datetime.now().isoformat()
        }

        session["messages"].append(message)
        session["updated_at"] = datetime.now().isoformat()

        self.save_data()
        return True

    def get_messages(self, session_id):
        session = self.sessions.get(session_id)

        if session is None:
            return []

        return session["messages"].copy()

    def get_session(self, session_id):
        return self.sessions.get(session_id)

    def list_sessions(self):
        return sorted(
            self.sessions.values(),
            key=lambda item: item["updated_at"],
            reverse=True
        )

    def rename_session(self, session_id, new_title):
        session = self.sessions.get(session_id)

        if session is None or not new_title.strip():
            return False

        session["title"] = new_title.strip()
        session["updated_at"] = datetime.now().isoformat()

        self.save_data()
        return True

    def delete_session(self, session_id):
        if session_id not in self.sessions:
            return False

        del self.sessions[session_id]
        self.save_data()
        return True

    def count(self):
        return len(self.sessions)
