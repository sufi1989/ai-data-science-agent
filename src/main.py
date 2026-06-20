import pandas as pd
from src.graph import app
from src.storage import save_run


# -------------------
# INTERACTIVE LOOP
# -------------------
while True:

    user_request = input("\nEnter your request (or type 'exit'): ")

    if user_request.lower() == "exit":
        break

    file_path = input("Enter CSV path (or press Enter for none): ").strip()

    df = None
    if file_path:
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded dataset: {df.shape}")
        except Exception as e:
            print("Failed to load CSV:", e)
            continue

    # -------------------
    # SAFETY CHECK
    # -------------------
    if df is None:
        print("\n No dataset provided. Profiler + SQL mode will be skipped.")
        print("Proceeding with pure text reasoning only.\n")

    # -------------------
    # INITIAL STATE
    # -------------------
    initial_state = {
        "user_request": user_request,
        "df": df,
        "attempts": 0
    }

    # -------------------
    # RUN GRAPH
    # -------------------
    result = app.invoke(initial_state)

    # -------------------
    # SAVE OUTPUTS
    # -------------------
    path = save_run(result)

    print("\n==================== RESULT ====================")
    print(result.get("review", "No review"))

    print("\n==================== MODE ====================")
    print(result.get("mode", "unknown"))

    print("\n==================== REPORT ====================")
    print(result.get("report", "No report generated"))

    print("\nSaved to:", path)