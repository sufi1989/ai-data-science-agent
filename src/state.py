from typing import TypedDict, Any, Dict, List


class State(TypedDict, total=False):
    # INPUT
    user_request: str
    df: Any

    # PROFILER
    profile: Dict[str, Any]
    profile_summary: str

    # PLANNING
    plan: str
    mode: str  # python | sql | hybrid

    # CODE
    code: str
    final_code: str

    # EXECUTION
    execution_result: Any   # FIXED (was str)
    execution_error: str
    execution_success: bool

    # REVIEW
    review: str
    approved: bool

    # REPORT
    report: str

    # CONTROL
    attempts: int

    # STORAGE
    run_path: str
    notebook_path: str

    artifacts: Dict[str, Any]

    # CHAT MEMORY (FUTURE)
    chat_history: List[Dict[str, str]]

    # OPTIONAL (recommended upgrade)
    messages: List[Dict[str, Any]]