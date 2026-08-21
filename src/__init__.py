"""
src
===
Package lõi cho hệ thống dự đoán kết quả FIFA World Cup 2026: Elo engine tùy
chỉnh, tiền xử lý dữ liệu / feature engineering, và mô phỏng Monte Carlo cho
vòng loại trực tiếp.

Gồm 3 module chính:
    - elo_engine          : tính điểm Elo cho các đội tuyển quốc gia
    - data_preprocessing   : làm sạch dữ liệu thô + xây dựng feature cho ML
    - simulator             : mô phỏng Monte Carlo vòng knockout World Cup

Import gọn qua package thay vì từng module con, ví dụ:
    from src import EloEngine, run_pipeline, run_monte_carlo
thay vì:
    from src.elo_engine import EloEngine
    from src.data_preprocessing import run_pipeline
    from src.simulator import run_monte_carlo
"""

from __future__ import annotations

__version__ = "0.1.0"

# ----------------------------------------------------------------------------
# elo_engine — tính điểm Elo
# ----------------------------------------------------------------------------
from .elo_engine import (
    DEFAULT_ELO,
    V1_PARAMS,
    V2_PARAMS,
    SEED_INHERITANCE,
    expected_score,
    goal_diff_multiplier,
    get_k_factor,
    match_outcome,
    EloEngine,
    run_elo_simulation,
)

# ----------------------------------------------------------------------------
# data_preprocessing — làm sạch dữ liệu + xây dựng feature
# ----------------------------------------------------------------------------
from .data_preprocessing import (
    PROJECT_ROOT,
    RAW_DIR,
    PROCESSED_DIR,
    TOURNAMENT_TYPE_LABELS,
    load_results,
    get_tournament_type,
    FormTracker,
    AttackDefenseTracker,
    HeadToHeadTracker,
    MatchCounterTracker,
    build_features,
    run_pipeline,
)

# ----------------------------------------------------------------------------
# simulator — mô phỏng Monte Carlo vòng knockout
# ----------------------------------------------------------------------------
from .simulator import (
    TeamSnapshot,
    compute_team_snapshots,
    build_match_features,
    ProbabilityCache,
    render_bracket_tree,
    simulate_knockout_match,
    simulate_knockout_bracket,
    run_monte_carlo,
)
from .eda_report import build_eda_report

__all__ = [
    "__version__",
    # elo_engine
    "DEFAULT_ELO",
    "V1_PARAMS",
    "V2_PARAMS",
    "SEED_INHERITANCE",
    "expected_score",
    "goal_diff_multiplier",
    "get_k_factor",
    "match_outcome",
    "EloEngine",
    "run_elo_simulation",
    # data_preprocessing
    "PROJECT_ROOT",
    "RAW_DIR",
    "PROCESSED_DIR",
    "TOURNAMENT_TYPE_LABELS",
    "load_results",
    "get_tournament_type",
    "FormTracker",
    "AttackDefenseTracker",
    "HeadToHeadTracker",
    "MatchCounterTracker",
    "build_features",
    "run_pipeline",
    # simulator
    "TeamSnapshot",
    "compute_team_snapshots",
    "build_match_features",
    "ProbabilityCache",
    "render_bracket_tree",
    "simulate_knockout_match",
    "simulate_knockout_bracket",
    "run_monte_carlo",
    # eda_report
    "build_eda_report",
]
