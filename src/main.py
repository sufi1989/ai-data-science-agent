import os
import pandas as pd
from datetime import datetime

from src.graph import app
from src.storage import save_run
from src.memory.project_store import ProjectStore


# =========================================================
# MEMORY INIT
# =========================================================
df = None
original_df = None

project_store = ProjectStore("projects")


# =========================================================
# PROJECT SELECTION
# =========================================================
def select_project():
    print("\n==================== PROJECT MENU ====================")
    print("1. New Project")
    print("2. Existing Project")

    choice = input("Select option: ").strip()

    if choice == "2":
        projects = project_store.list_projects()

        if not projects:
            print("No existing projects found. Creating new one.")
            return create_new_project()

        print("\nAvailable projects:")
        for i, p in enumerate(projects):
            print(f"{i + 1}. {p}")

        idx = int(input("Select project: ")) - 1
        project_id = projects[idx]

        state = project_store.load(project_id)

        print(f"\nLoaded project: {project_id}")

        return project_id, state

    return create_new_project()


def create_new_project():
    project_id = input("Enter new project name: ").strip()
    project_store.create(project_id)

    print(f"Created project: {project_id}")

    return project_id, {}


# =========================================================
# START SESSION
# =========================================================
project_id, saved_state = select_project()


# =========================================================
# RECOVER DATA (IF EXISTS IN PROJECT STATE)
# =========================================================
df = None
original_df = None


# =========================================================
# INTERACTIVE LOOP
# =========================================================
while True:

    user_request = input("\nEnter your request (or type 'exit'): ")

    if user_request.lower() == "exit":
        break

    # =====================================================
    # DATA HANDLING (FIXED LOGIC)
    # =====================================================
    print("\nDATA OPTIONS:")
    print("1. Keep current dataset")
    print("2. Load new dataset")
    print("3. No dataset (text-only mode)")

    data_choice = input("Select option: ").strip()

    file_path = None

    if data_choice == "2":
        file_path = input("Enter CSV path: ").strip()

    elif data_choice == "3":
        df = None
        original_df = None

    # -------------------
    # LOAD DATASET ONLY IF REQUESTED
    # -------------------
    if file_path:
        try:
            df = pd.read_csv(file_path)
            original_df = df.copy()
            print(f"\nLoaded dataset: {df.shape}")

        except Exception as e:
            print("Failed to load CSV:", e)
            continue

    # =====================================================
    # BUILD STATE (CLEAN)
    # =====================================================
    initial_state = {
        "project_id": project_id,
        "user_request": user_request,
        "df": df,
        "original_df": original_df,

        # fresh per request
        "attempts": 0,

        # runtime plotting control
        "run_path": None
    }

    # =====================================================
    # RUN GRAPH
    # =====================================================
    result = app.invoke(initial_state)

    # =====================================================
    # UPDATE RUNTIME DATAFRAME
    # =====================================================
    df = result.get("df", df)

    # =====================================================
    # BUILD HISTORY SAFELY
    # =====================================================
    new_entry = {
        "timestamp": datetime.now().isoformat(),
        "request": user_request,
        "plan": result.get("plan"),
        "result": result.get("execution_result"),
        "review": result.get("review")
    }

    saved_state.setdefault("history", [])
    saved_state["history"].append(new_entry)

    # =====================================================
    # SAVE PROJECT STATE (SAFE)
    # =====================================================
    project_store.save(project_id, {
        "project_id": project_id,
        "history": saved_state["history"],
        "last_request": user_request,
        "last_plan": result.get("plan"),
        "last_report": result.get("report")
    })

    # =====================================================
    # SAVE RUN OUTPUT
    # =====================================================
    path = save_run(result)

    # =====================================================
    # OUTPUT
    # =====================================================
    print("\n==================== RESULT ====================")
    print(result.get("review", "No review"))

    print("\n==================== PLAN ====================")
    print(result.get("plan", "No plan"))

    print("\n==================== REPORT ====================")
    print(result.get("report", "No report generated"))

    print("\nSaved to:", path)