from typing import TypedDict, Any, Optional


class State(TypedDict, total=False):
    # -------------------
    # Input
    # -------------------
    user_request: str
    df: Any

    # -------------------
    # Planning / generation
    # -------------------
    plan: str
    code: str
    final_code: str

    # -------------------
    # Execution layer
    # -------------------
    execution_result: str
    execution_error: str
    execution_success: bool

    # -------------------
    # Review layer
    # -------------------
    review: str
    approved: bool

    # -------------------
    # Control / retry logic
    # -------------------
    attempts: int