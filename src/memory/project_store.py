import os
import json
import pandas as pd
from datetime import datetime

BASE_DIR = "projects"


# =========================================================
# PATH UTIL
# =========================================================
def _project_path(project_id: str):
    return os.path.join(BASE_DIR, project_id)


def _json_path(project_id: str, filename: str):
    return os.path.join(_project_path(project_id), filename)


# =========================================================
# SAFE SERIALIZATION
# =========================================================
def _make_json_safe(data: dict):
    """
    Removes non-serializable objects safely without destroying structure.
    """
    if not isinstance(data, dict):
        return str(data)

    safe = {}

    for k, v in data.items():

        # drop raw dataframe (too large / unsafe)
        if isinstance(v, pd.DataFrame):
            safe[k] = {
                "type": "DataFrame",
                "shape": v.shape,
                "columns": list(v.columns)
            }
            continue

        try:
            json.dumps(v)
            safe[k] = v

        except Exception:
            # nested fallback
            if isinstance(v, (list, dict)):
                safe[k] = str(v)
            else:
                safe[k] = str(v)

    return safe


def _save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# PROJECT STORE
# =========================================================
class ProjectStore:

    def __init__(self, base_dir=BASE_DIR):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    # -----------------------------
    # LIST PROJECTS
    # -----------------------------
    def list_projects(self):
        if not os.path.exists(self.base_dir):
            return []

        return [
            p for p in os.listdir(self.base_dir)
            if os.path.isdir(os.path.join(self.base_dir, p))
        ]

    # -----------------------------
    # CREATE PROJECT
    # -----------------------------
    def create(self, project_id: str):
        path = _project_path(project_id)
        os.makedirs(path, exist_ok=True)

        state = {
            "project_id": project_id,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "history": [],
            "chat_history": [],
            "active_session": True
        }

        _save_json(_json_path(project_id, "state.json"), state)
        _save_json(_json_path(project_id, "history.json"), [])

        return state

    # -----------------------------
    # LOAD PROJECT
    # -----------------------------
    def load(self, project_id: str):
        path = _project_path(project_id)
        os.makedirs(path, exist_ok=True)

        state = _load_json(_json_path(project_id, "state.json"))
        history = _load_json(_json_path(project_id, "history.json"))

        if state is None:
            return self.create(project_id)

        state["history"] = history if history else []
        state["last_loaded_at"] = datetime.now().isoformat()
        state["active_session"] = True

        return state

    # -----------------------------
    # SAVE PROJECT STATE
    # -----------------------------
    def save(self, project_id: str, state: dict, df=None):
        path = _project_path(project_id)
        os.makedirs(path, exist_ok=True)

        state["last_updated"] = datetime.now().isoformat()

        # -------------------------
        # SAFE STATE
        # -------------------------
        safe_state = _make_json_safe(state)

        # keep history consistent (important fix)
        if "history" in state and isinstance(state["history"], list):
            safe_state["history"] = state["history"]

        # -------------------------
        # STATE FILE
        # -------------------------
        _save_json(_json_path(project_id, "state.json"), safe_state)

        # -------------------------
        # HISTORY FILE
        # -------------------------
        _save_json(
            _json_path(project_id, "history.json"),
            safe_state.get("history", [])
        )

        # -------------------------
        # DATASET STORAGE
        # -------------------------
        if df is not None:
            try:
                if isinstance(df, pd.DataFrame):
                    df.to_csv(os.path.join(path, "dataset.csv"), index=False)
            except Exception as e:
                _save_json(_json_path(project_id, "dataset_error.json"), {
                    "error": str(e)
                })

    # -----------------------------
    # APPEND HISTORY STEP
    # -----------------------------
    def append_history(self, state: dict, entry: dict):
        if "history" not in state or state["history"] is None:
            state["history"] = []

        entry["timestamp"] = datetime.now().isoformat()
        state["history"].append(entry)

        # keep only last 50 steps
        state["history"] = state["history"][-50:]

        return state