
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROFILE_FILE = DATA_DIR / "user_profile.json"


class NexaMindUserProfile:
    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.profile = self._load()

    def _load(self):
        if not PROFILE_FILE.exists():
            return {
                "name": None,
                "language": "bn",
                "preferences": {},
                "created_at": datetime.now().isoformat(timespec="seconds")
            }

        try:
            with PROFILE_FILE.open("r", encoding="utf-8") as file:
                data = json.load(file)
                if isinstance(data, dict):
                    return data
        except (json.JSONDecodeError, OSError):
            pass

        return {
            "name": None,
            "language": "bn",
            "preferences": {},
            "created_at": datetime.now().isoformat(timespec="seconds")
        }

    def _save(self):
        temp_file = PROFILE_FILE.with_suffix(".tmp")
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(self.profile, file, ensure_ascii=False, indent=2)
        temp_file.replace(PROFILE_FILE)

    def set_name(self, name):
        if not isinstance(name, str) or not name.strip():
            return False
        self.profile["name"] = name.strip()
        self._save()
        return True

    def get_name(self):
        return self.profile.get("name")

    def set_language(self, language):
        if language not in ["bn", "en"]:
            return False
        self.profile["language"] = language
        self._save()
        return True

    def get_language(self):
        return self.profile.get("language", "bn")

    def set_preference(self, key, value):
        if not isinstance(key, str) or not key.strip():
            return False
        self.profile.setdefault("preferences", {})[key.strip()] = value
        self._save()
        return True

    def get_preference(self, key, default=None):
        return self.profile.get("preferences", {}).get(key, default)

    def get_profile(self):
        return dict(self.profile)

    def clear_preferences(self):
        self.profile["preferences"] = {}
        self._save()
