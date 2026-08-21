"""
test_elo_and_features.py
=========================
Bộ kiểm tra nhanh cho elo_engine.py và data_preprocessing.py.

Chạy bằng: python -m tests.test_elo_and_features
(hoặc dùng pytest nếu đã cài: pytest tests/)
"""

from src.elo_engine import (
    EloEngine,
    expected_score,
    get_k_factor,
    goal_diff_multiplier,
    match_outcome,
    run_elo_simulation,
)
from src.data_preprocessing import (
    AttackDefenseTracker,
    HeadToHeadTracker,
    MatchCounterTracker,
    build_features,
    get_tournament_type,
    load_results,
)
from src.simulator import (
    ProbabilityCache,
    TeamSnapshot,
    render_bracket_tree,
    run_monte_carlo,
    simulate_knockout_bracket,
    simulate_knockout_match,
)
from src.eda_report import build_eda_report


# ----------------------------------------------------------------------------
# Test báo cáo EDA
# ----------------------------------------------------------------------------

def test_build_eda_report_creates_summary_and_plots(tmp_path):
    import pandas as pd

    matches = pd.DataFrame(
        [
            {"date": "2020-01-01", "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": False},
            {"date": "2020-02-01", "home_team": "B", "away_team": "C", "home_score": 0, "away_score": 0, "tournament": "Friendly", "neutral": False},
            {"date": "2021-01-01", "home_team": "C", "away_team": "A", "home_score": 1, "away_score": 3, "tournament": "World Cup", "neutral": True},
        ]
    )
    summary, figure_paths = build_eda_report(matches, output_dir=tmp_path)

    assert summary["match_count"] == 3
    assert summary["team_count"] == 3
    assert summary["date_min"] == pd.Timestamp("2020-01-01")
    assert summary["date_max"] == pd.Timestamp("2021-01-01")
    assert summary["tournament_distribution"]["Friendly"] == 2
    assert len(figure_paths) == 3
    for path in figure_paths:
        assert path.exists()


# ----------------------------------------------------------------------------
# Test các hàm công thức thuần (pure functions)
# ----------------------------------------------------------------------------

def test_expected_score_equal_elo():
    assert abs(expected_score(1500, 1500) - 0.5) < 1e-9


def test_expected_score_400_gap():
    # Chênh lệch 400 điểm Elo -> xác suất thắng lý thuyết ~ 10/11 ≈ 0.9091
    exp = expected_score(1900, 1500)
    assert abs(exp - 10 / 11) < 1e-4


def test_goal_diff_multiplier():
    assert goal_diff_multiplier(0) == 1.0
    assert goal_diff_multiplier(1) == 1.0
    assert goal_diff_multiplier(2) == 1.5
    assert goal_diff_multiplier(3) == (11 + 3) / 8
    assert goal_diff_multiplier(5) == (11 + 5) / 8


def test_get_k_factor_categories():
    k = dict(k_world_cup=60, k_qualif=30, k_continental=50, k_friendly=20, k_default=40)
    assert get_k_factor("FIFA World Cup", **k) == 60
    assert get_k_factor("FIFA World Cup qualification", **k) == 30
    assert get_k_factor("Friendly", **k) == 20
    assert get_k_factor("UEFA Euro", **k) == 50
    assert get_k_factor("Some Random Cup", **k) == 40


def test_match_outcome():
    assert match_outcome(2, 1) == (1.0, 0.0)
    assert match_outcome(1, 2) == (0.0, 1.0)
    assert match_outcome(1, 1) == (0.5, 0.5)


# ----------------------------------------------------------------------------
# Test EloEngine (stateful)
# ----------------------------------------------------------------------------

def test_elo_engine_single_match_manual_calc():
    """A vs B, cùng Elo 1500, A thắng 1-0, neutral, K=40 -> delta = 40*1.0*0.5 = 20."""
    engine = EloEngine(
        k_world_cup=40, k_qualif=40, k_continental=40, k_friendly=40, k_default=40,
        home_adv=0,
    )
    new_home, new_away = engine.update("A", "B", 1, 0, "Friendly", neutral=True)
    assert abs(new_home - 1520.0) < 1e-9
    assert abs(new_away - 1480.0) < 1e-9


def test_elo_engine_seed_inheritance():
    """Đội mới phải kế thừa đúng Elo của đội tiền nhiệm tại lần xuất hiện đầu tiên."""
    engine = EloEngine(
        k_world_cup=40, k_qualif=40, k_continental=40, k_friendly=40, k_default=40,
        home_adv=0,
        seed_inheritance={"NewTeam": "OldTeam"},
    )
    # Cho OldTeam thi đấu trước để có Elo khác 1500
    engine.update("OldTeam", "X", 3, 0, "Friendly", neutral=True)
    old_team_elo = engine.get_elo("OldTeam")
    assert old_team_elo != 1500.0

    # NewTeam lần đầu xuất hiện phải kế thừa đúng Elo đó
    new_team_elo = engine.get_elo("NewTeam")
    assert abs(new_team_elo - old_team_elo) < 1e-9


def test_elo_zero_sum_without_seeding():
    """Không có seed_inheritance, tổng Elo phải bảo toàn quanh n * DEFAULT_ELO."""
    import numpy as np
    import pandas as pd

    # Tạo vài trận giả lập đơn giản, không seed
    rows = [
        {"date": pd.Timestamp("2020-01-01"), "home_team": "A", "away_team": "B",
         "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": False},
        {"date": pd.Timestamp("2020-01-02"), "home_team": "B", "away_team": "C",
         "home_score": 0, "away_score": 0, "tournament": "Friendly", "neutral": False},
        {"date": pd.Timestamp("2020-01-03"), "home_team": "C", "away_team": "A",
         "home_score": 1, "away_score": 3, "tournament": "Friendly", "neutral": False},
    ]
    matches = pd.DataFrame(rows)
    elo_final, _ = run_elo_simulation(matches, seed_inheritance={})
    total = sum(elo_final.values())
    n = len(elo_final)
    assert abs(total - n * 1500.0) < 1e-6, "Không seed -> phải zero-sum tuyệt đối"


# ----------------------------------------------------------------------------
# Test build_features: không leak, nhất quán với elo_engine
# ----------------------------------------------------------------------------

def test_build_features_no_leakage_on_synthetic_data():
    """
    Elo 'pre' của trận thứ N phải khớp với Elo 'post' của trận thứ N-1 của
    cùng đội đó -- đảm bảo feature không leak thông tin từ trận hiện tại.
    """
    import pandas as pd

    rows = [
        {"date": pd.Timestamp("2020-01-01"), "home_team": "A", "away_team": "B",
         "home_score": 2, "away_score": 1, "tournament": "Friendly", "neutral": False},
        {"date": pd.Timestamp("2020-02-01"), "home_team": "A", "away_team": "C",
         "home_score": 0, "away_score": 0, "tournament": "Friendly", "neutral": False},
        {"date": pd.Timestamp("2020-03-01"), "home_team": "D", "away_team": "A",
         "home_score": 1, "away_score": 3, "tournament": "Friendly", "neutral": False},
    ]
    matches = pd.DataFrame(rows)
    features_df, elo_final, elo_history_df = build_features(matches, seed_inheritance={})

    # Elo của A trước trận 2 (home_elo, vì A là home) phải bằng elo_final tạm
    # thời sau trận 1 (away_elo trong trận 1, vì A là away ở đó... ở đây A là home)
    elo_a_pre_match2 = features_df.iloc[1]["home_elo"]  # A là home ở trận 2
    elo_a_post_match1 = elo_history_df.iloc[0]["home_elo_post"]  # A là home ở trận 1
    assert abs(elo_a_pre_match2 - elo_a_post_match1) < 1e-9

    elo_a_pre_match3 = features_df.iloc[2]["away_elo"]  # A là away ở trận 3
    elo_a_post_match2 = elo_history_df.iloc[1]["home_elo_post"]  # A là home ở trận 2
    assert abs(elo_a_pre_match3 - elo_a_post_match2) < 1e-9


def test_build_features_matches_elo_engine_final_ratings():
    """Elo cuối cùng từ build_features phải khớp tuyệt đối với run_elo_simulation
    khi dùng cùng tham số (kiểm tra trên dữ liệu thật, mẫu nhỏ để chạy nhanh)."""
    matches = load_results().head(2000)  # mẫu nhỏ cho test nhanh
    features_df, elo_final_fp, _ = build_features(matches)
    elo_final_engine, _ = run_elo_simulation(matches)

    assert set(elo_final_fp.keys()) == set(elo_final_engine.keys())
    for team in elo_final_fp:
        assert abs(elo_final_fp[team] - elo_final_engine[team]) < 1e-6, (
            f"Elo lệch cho {team}: {elo_final_fp[team]} vs {elo_final_engine[team]}"
        )


# ----------------------------------------------------------------------------
# Test tournament_type
# ----------------------------------------------------------------------------

def test_get_tournament_type():
    assert get_tournament_type("FIFA World Cup") == 0
    assert get_tournament_type("UEFA Euro") == 1
    assert get_tournament_type("FIFA World Cup qualification") == 2
    assert get_tournament_type("UEFA Euro qualification") == 2
    assert get_tournament_type("Friendly") == 3
    assert get_tournament_type("Some Random Cup") == 4


def test_render_bracket_tree_for_32_teams():
    teams = [f"Team {i}" for i in range(1, 33)]
    tree = render_bracket_tree(teams)

    assert "Round of 32" in tree
    assert "Round of 16" in tree
    assert "Quarterfinals" in tree
    assert "Semifinals" in tree
    assert "Final" in tree
    assert "Team 1 vs Team 2" in tree
    assert "Team 31 vs Team 32" in tree


# ----------------------------------------------------------------------------
# Test AttackDefenseTracker
# ----------------------------------------------------------------------------

def test_attack_defense_tracker_basic():
    tracker = AttackDefenseTracker(n=5, default_goals=1.0)
    # Chưa có lịch sử -> trả về default
    assert tracker.get_attack_strength("A") == 1.0
    assert tracker.get_defense_strength("A") == 1.0

    tracker.record("A", goals_for=3, goals_against=1)
    tracker.record("A", goals_for=1, goals_against=1)
    # attack = mean(3,1) = 2.0 ; defense = mean(1,1) = 1.0
    assert abs(tracker.get_attack_strength("A") - 2.0) < 1e-9
    assert abs(tracker.get_defense_strength("A") - 1.0) < 1e-9


def test_attack_defense_tracker_window_limit():
    tracker = AttackDefenseTracker(n=3)
    for gf in [1, 2, 3, 4, 5]:
        tracker.record("A", goals_for=gf, goals_against=0)
    # Chỉ giữ 3 giá trị gần nhất: [3,4,5] -> mean = 4.0
    assert abs(tracker.get_attack_strength("A") - 4.0) < 1e-9


# ----------------------------------------------------------------------------
# Test HeadToHeadTracker
# ----------------------------------------------------------------------------

def test_head_to_head_tracker_symmetry():
    """H2H phải đối xứng: góc nhìn A vs B phải là số đối của góc nhìn B vs A."""
    tracker = HeadToHeadTracker(n=5)
    # Chưa có lịch sử -> default = 0
    assert tracker.get_h2h_goal_diff("A", "B") == 0.0
    assert tracker.get_h2h_goal_diff("B", "A") == 0.0

    # A (home) thắng B 3-1 -> diff cho A = +2
    tracker.record(home="A", away="B", home_score=3, away_score=1)
    diff_a_perspective = tracker.get_h2h_goal_diff("A", "B")
    diff_b_perspective = tracker.get_h2h_goal_diff("B", "A")
    assert abs(diff_a_perspective - 2.0) < 1e-9
    assert abs(diff_b_perspective - (-2.0)) < 1e-9


def test_head_to_head_tracker_reversed_home_away():
    """Kết quả phải tích lũy đúng dù 2 đội đổi vai trò home/away qua các lần gặp."""
    tracker = HeadToHeadTracker(n=5)
    tracker.record(home="A", away="B", home_score=2, away_score=0)  # A +2
    tracker.record(home="B", away="A", home_score=1, away_score=3)  # A +2 (away)
    # Cả 2 lần A đều "thắng +2" dù lần 2 A là away -> trung bình góc nhìn A = +2
    assert abs(tracker.get_h2h_goal_diff("A", "B") - 2.0) < 1e-9
    assert abs(tracker.get_h2h_goal_diff("B", "A") - (-2.0)) < 1e-9


# ----------------------------------------------------------------------------
# Test MatchCounterTracker
# ----------------------------------------------------------------------------

def test_match_counter_tracker():
    import pandas as pd

    tracker = MatchCounterTracker(default_days_rest=30.0)
    assert tracker.get_total_matches_played("A") == 0
    assert tracker.get_days_since_last_match("A", pd.Timestamp("2020-01-01")) == 30.0

    tracker.record("A", pd.Timestamp("2020-01-01"))
    assert tracker.get_total_matches_played("A") == 1

    days = tracker.get_days_since_last_match("A", pd.Timestamp("2020-01-08"))
    assert days == 7

    tracker.record("A", pd.Timestamp("2020-01-08"))
    assert tracker.get_total_matches_played("A") == 2


# ----------------------------------------------------------------------------
# Test build_features với feature mới: không leak, tính đúng
# ----------------------------------------------------------------------------

def test_build_features_h2h_and_rest_no_leakage():
    """
    Kiểm tra trên dữ liệu giả lập nhỏ: h2h_goal_diff và days_rest của trận N
    phải chỉ phụ thuộc vào các trận TRƯỚC trận N, không bao gồm trận N.
    """
    import pandas as pd

    rows = [
        # A vs B lần 1: A thắng 3-1
        {"date": pd.Timestamp("2020-01-01"), "home_team": "A", "away_team": "B",
         "home_score": 3, "away_score": 1, "tournament": "Friendly", "neutral": False},
        # A vs B lần 2 (10 ngày sau): h2h_goal_diff phải = +2 (từ lần 1), KHÔNG phải 0
        {"date": pd.Timestamp("2020-01-11"), "home_team": "A", "away_team": "B",
         "home_score": 0, "away_score": 0, "tournament": "Friendly", "neutral": False},
    ]
    matches = pd.DataFrame(rows)
    features_df, _, _ = build_features(matches, seed_inheritance={})

    # Trận đầu: chưa có lịch sử đối đầu -> default 0
    assert features_df.iloc[0]["h2h_goal_diff"] == 0.0
    # Trận đầu: A và B đều chưa đá -> days_rest mặc định 30
    assert features_df.iloc[0]["home_days_rest"] == 30.0
    assert features_df.iloc[0]["home_total_matches"] == 0

    # Trận 2: h2h phải phản ánh kết quả TRẬN 1 (A thắng 3-1 -> diff=+2), không phải 0
    assert abs(features_df.iloc[1]["h2h_goal_diff"] - 2.0) < 1e-9
    # Trận 2: days_rest phải là 10 ngày (từ 2020-01-01 đến 2020-01-11)
    assert features_df.iloc[1]["home_days_rest"] == 10
    assert features_df.iloc[1]["away_days_rest"] == 10
    # Trận 2: cả 2 đội đã đá đúng 1 trận trước đó
    assert features_df.iloc[1]["home_total_matches"] == 1
    assert features_df.iloc[1]["away_total_matches"] == 1


def test_build_features_attack_defense_no_leakage():
    """attack/defense strength của trận N không được tính cả goals của trận N."""
    import pandas as pd

    rows = [
        {"date": pd.Timestamp("2020-01-01"), "home_team": "A", "away_team": "B",
         "home_score": 5, "away_score": 0, "tournament": "Friendly", "neutral": False},
        {"date": pd.Timestamp("2020-02-01"), "home_team": "A", "away_team": "C",
         "home_score": 0, "away_score": 0, "tournament": "Friendly", "neutral": False},
    ]
    matches = pd.DataFrame(rows)
    features_df, _, _ = build_features(matches, seed_inheritance={})

    # Trận 1: A chưa có lịch sử -> default (1.0)
    assert features_df.iloc[0]["home_attack_strength"] == 1.0
    # Trận 2: attack_strength của A phải phản ánh trận 1 (ghi 5 bàn), = 5.0,
    # KHÔNG bị pha trộn với 0 bàn của chính trận 2
    assert abs(features_df.iloc[1]["home_attack_strength"] - 5.0) < 1e-9


# ----------------------------------------------------------------------------
# Test simulator.py — ProbabilityCache, knockout match/bracket, Monte Carlo
# ----------------------------------------------------------------------------

class _DeterministicModel:
    """Model giả hoàn toàn xác định: A luôn thắng B với P=[0.9, 0.05, 0.05]
    bất kể thứ tự home/away, dùng để test logic mà không phụ thuộc random."""

    def predict_proba(self, X):
        import numpy as np
        return np.array([[0.9, 0.05, 0.05]])


def test_probability_cache_reduces_model_calls():
    """Cache phải chỉ gọi model 1 lần cho mỗi cặp (home, away) riêng biệt,
    dù được gọi nhiều lần với cùng cặp đó."""
    import pandas as pd

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]
    snapshots = {
        "A": TeamSnapshot("A", 1800, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01")),
        "B": TeamSnapshot("B", 1600, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01")),
    }
    cache = ProbabilityCache(
        model=_DeterministicModel(), feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"), host_countries=set(),
    )

    for _ in range(100):
        cache.get("A", "B")  # luôn cùng 1 cặp -> chỉ tính 1 lần

    assert cache.n_model_calls == 1
    assert cache.cache_size() == 1

    # Cặp ngược lại (B, A) là khóa khác -> phải gọi model thêm 1 lần
    cache.get("B", "A")
    assert cache.n_model_calls == 2
    assert cache.cache_size() == 2


def test_knockout_match_always_has_winner():
    """Trận knockout không bao giờ được trả về hòa -- luôn phải có 1 đội thắng,
    kể cả khi model trả P(draw) cao."""
    import pandas as pd
    import numpy as np

    class _AlwaysDrawModel:
        def predict_proba(self, X):
            return np.array([[0.1, 0.8, 0.1]])  # P(draw) rất cao

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]
    snapshots = {
        "A": TeamSnapshot("A", 1700, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01")),
        "B": TeamSnapshot("B", 1700, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01")),
    }
    cache = ProbabilityCache(
        model=_AlwaysDrawModel(), feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"), host_countries=set(),
    )
    rng = np.random.default_rng(42)

    winners = {simulate_knockout_match("A", "B", cache, rng) for _ in range(200)}
    assert winners <= {"A", "B"}, "Kết quả knockout phải luôn là A hoặc B, không có hòa"
    assert len(winners) == 2, "Với 200 lượt và P(draw)=0.8, phải có lúc A thắng và lúc B thắng (qua coin-flip)"


def test_knockout_bracket_structure_8_teams():
    """Bracket 8 đội phải tạo đúng cấu trúc: round_of_16=None (không có ở size 8),
    quarterfinalists=8 đội (chính là bracket đầu vào), semifinalists=4, finalists=2."""
    import pandas as pd
    import numpy as np

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]
    teams = [f"T{i}" for i in range(8)]
    snapshots = {
        t: TeamSnapshot(t, 1500 + i*10, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01"))
        for i, t in enumerate(teams)
    }
    cache = ProbabilityCache(
        model=_DeterministicModel(), feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"), host_countries=set(),
    )
    rng = np.random.default_rng(42)

    result = simulate_knockout_bracket(teams, cache, rng)

    assert result["round_of_16"] is None  # bracket chỉ có 8 đội, không có vòng 16
    assert len(result["quarterfinalists"]) == 8
    assert set(result["quarterfinalists"]) == set(teams)
    assert len(result["semifinalists"]) == 4
    assert len(result["finalists"]) == 2
    assert result["champion"] in teams


def test_monte_carlo_strong_team_wins_more_long_run():
    """Đội có Elo cao hơn rõ rệt phải có xác suất vô địch cao hơn về dài hạn
    -- kiểm chứng bằng chính _FakeModel có sẵn trong src/simulator.py."""
    import pandas as pd
    from src.simulator import _FakeModel

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]
    teams_elo = {"Strong": 2100, "Weak1": 1450, "Weak2": 1500, "Weak3": 1480}
    snapshots = {
        name: TeamSnapshot(name, elo, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01"))
        for name, elo in teams_elo.items()
    }
    cache = ProbabilityCache(
        model=_FakeModel(), feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"), host_countries=set(),
    )

    results = run_monte_carlo(
        list(teams_elo.keys()), cache, n_simulations=5000, seed=42,
    )

    champ_prob = results["champion_probability"]
    assert champ_prob.get("Strong", 0) > champ_prob.get("Weak1", 0)
    assert champ_prob.get("Strong", 0) > 0.5, (
        "Đội Elo 2100 vs 3 đội ~1500 phải có xác suất vô địch áp đảo (>50%)"
    )
    # Tổng xác suất vô địch của mọi đội phải = 1 (mỗi lượt luôn có đúng 1 nhà vô địch)
    assert abs(sum(champ_prob.values()) - 1.0) < 1e-9


def test_monte_carlo_cache_size_bounded():
    """Số lần gọi model thật phải nhỏ hơn rất nhiều so với n_simulations *
    số trận/lượt -- đây là tiêu chí cốt lõi của kiến trúc cache (tránh việc
    gọi model.predict_proba lặp lại trong vòng lặp Monte Carlo lớn)."""
    import pandas as pd
    from src.simulator import _FakeModel

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]
    teams = [f"T{i}" for i in range(8)]
    snapshots = {
        t: TeamSnapshot(t, 1500 + i*20, 1.5, 1.3, 1.1, 50, pd.Timestamp("2026-06-01"))
        for i, t in enumerate(teams)
    }
    cache = ProbabilityCache(
        model=_FakeModel(), feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"), host_countries=set(),
    )

    n_sim = 10_000
    results = run_monte_carlo(teams, cache, n_simulations=n_sim, seed=42)

    matches_per_sim = 7  # bracket 8 đội: 4+2+1 = 7 trận/lượt
    naive_calls = n_sim * matches_per_sim
    # Cache phải giảm số lần gọi model đi RẤT nhiều (ít nhất 100x ở quy mô này)
    assert results["n_model_calls"] < naive_calls / 100
    # Giới hạn cứng lý thuyết: tối đa C(8,2)*2 = 56 cặp có thứ tự (home,away)
    assert results["n_model_calls"] <= 56


# ----------------------------------------------------------------------------
# Runner đơn giản (không cần pytest)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    test_functions = [obj for name, obj in list(globals().items()) if name.startswith("test_")]

    passed, failed = 0, 0
    for fn in test_functions:
        try:
            fn()
            print(f"✓ {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"✗ {fn.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)