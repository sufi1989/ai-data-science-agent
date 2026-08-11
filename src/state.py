from typing import TypedDict, Any, Dict, List, Optional


class State(TypedDict, total=False):
    """
    Central runtime state for LangGraph pipeline.
    Lightweight, execution-first design.
    """

    # =====================================================
    # PROJECT / SESSION
    # =====================================================
    project_id: str
    session_id: str
    step_history: List[Dict[str, Any]]

    # =====================================================
    # INPUT
    # =====================================================
    user_request: str
    df: Any
    original_df: Any

    # =====================================================
    # PROFILING (FACTUAL ONLY)
    # =====================================================
    profile: Dict[str, Any]
    profile_summary: str

    # =====================================================
    # PLANNING
    # =====================================================
    plan: str

    # =====================================================
    # CODE
    # =====================================================
    code: str
    final_code: str

    # =====================================================
    # EXECUTION RESULTS
    # =====================================================
    execution_result: Any
    execution_error: str
    execution_success: bool
    execution_logs: List[Dict[str, Any]]

    # =====================================================
    # DATA TRANSFORMATIONS
    # =====================================================
    transformations: List[Dict[str, Any]]

    # =====================================================
    # ARTIFACTS (PLOTS / FILES)
    # =====================================================
    artifacts: Dict[str, Any]

    # =====================================================
    # REVIEW
    # =====================================================
    review: str
    approved: bool
    attempts: int

    # =====================================================
    # REPORT
    # =====================================================
    report: str

    # =====================================================
    # RUNTIME CONFIG
    # =====================================================
    run_path: Optional[str]
    notebook_path: Optional[str]

    plot_config: Dict[str, Any]

    # =====================================================
    # OPTIONAL MEMORY (NOT CORE FLOW)
    # =====================================================
    chat_history: Optional[List[Dict[str, Any]]]
    messages: Optional[List[Dict[str, Any]]]