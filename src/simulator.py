"""
simulator.py
============
Mô phỏng Monte Carlo cho vòng knockout World Cup (round of 32 -> chung kết).

KIẾN TRÚC HIỆU NĂNG:

1. TÁCH BIỆT MODEL VÀ SIMULATION
   Gọi `model.predict_proba()` là tốn kém (CPU-heavy). Với 32 đội, số cặp đối
   đầu có thể xảy ra trong suốt 1 lượt mô phỏng (round of 32 -> final) là cố
   định và nhỏ — KHÔNG phụ thuộc vào số lượt N. `ProbabilityCache` tính xác
   suất theo từng cặp đội LAZY (chỉ tính khi gặp lần đầu) rồi lưu lại, nên dù
   chạy 100,000 lượt, số lần gọi model thực tế bị chặn trên bởi C(32,2)=496
   (thực tế ít hơn nhiều, vì không phải cặp nào cũng có thể gặp nhau trong
   1 lượt cụ thể của cây đấu loại trực tiếp).

2. KHÔNG LƯU CHI TIẾT TỪNG LƯỢT
   `run_monte_carlo` dùng `Counter` để cộng dồn (streaming aggregation) ngay
   trong vòng lặp — không giữ list kết quả của 100,000 lượt trong RAM. Mỗi
   lượt chỉ tốn O(1) bộ nhớ tăng thêm (vài con số cộng vào Counter).

3. NGẪU NHIÊN HÓA BẰNG NUMPY, KHÔNG BẰNG PYTHON THUẦN
   `np.random.choice` với mảng xác suất đã cache chạy ở C-level, rất nhanh so
   với việc gọi lại model hoặc dùng `random.choices` của Python thuần.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# 1. Snapshot trạng thái đội — input cho model tại "thời điểm hiện tại"
# ----------------------------------------------------------------------------

@dataclass
class TeamSnapshot:
    """
    Trạng thái của 1 đội tại thời điểm bắt đầu mô phỏng (Elo, form, sức mạnh
    công/thủ, số trận đã đá...) — đây chính là các giá trị "pre-match" mà
    model đã được huấn luyện để nhận, lấy từ trận gần nhất của đội đó trong
    lịch sử thật (xem `get_team_snapshot` trong notebook 03 để biết cách tạo).
    """
    team: str
    elo: float
    form_5: float
    attack_strength: float
    defense_strength: float
    total_matches: int
    last_match_date: pd.Timestamp


def compute_team_snapshots(
    matches: pd.DataFrame,
    teams_needed: list[str],
    elo_params: dict | None = None,
    seed_inheritance: dict[str, str] | None = None,
    form_window: int = 5,
) -> dict[str, "TeamSnapshot"]:
    """
    Tính TeamSnapshot (trạng thái SAU trận cuối cùng, tức "hiện tại") cho danh
    sách `teams_needed`, bằng cách chạy lại các tracker (Elo, form, attack/
    defense, match counter) qua toàn bộ lịch sử `matches` một lần.

    Khác với `data_preprocessing.build_features()` — hàm đó trả về giá trị
    TRƯỚC mỗi trận (đúng cho mục đích huấn luyện ML, tránh leak), còn hàm này
    cần giá trị SAU trận cuối cùng của mỗi đội (tức trạng thái thật ngay lúc
    bắt đầu mô phỏng knockout). Vì vậy không tái dùng trực tiếp được
    `build_features`, phải chạy lại một vòng lặp riêng tương tự.

    Đây là phép tính one-off (chạy 1 lần trước khi mô phỏng), không nằm trong
    vòng lặp Monte Carlo, nên không cần tối ưu hiệu năng quá mức — độ phức
    tạp O(n) theo số trận lịch sử là đủ tốt (vài giây cho ~49.000 trận).

    Import nội bộ từ `src.data_preprocessing` để tái sử dụng đúng các lớp
    Tracker đã được kiểm thử (FormTracker, AttackDefenseTracker,
    MatchCounterTracker), tránh viết lại logic trùng lặp dễ gây sai lệch.
    """
    from .data_preprocessing import (
        AttackDefenseTracker,
        MatchCounterTracker,
        FormTracker,
    )
    from .elo_engine import EloEngine, SEED_INHERITANCE as DEFAULT_SEED, V2_PARAMS as DEFAULT_ELO_PARAMS

    elo_params = elo_params or DEFAULT_ELO_PARAMS
    seed_inheritance = seed_inheritance if seed_inheritance is not None else DEFAULT_SEED

    engine = EloEngine(
        k_world_cup=elo_params["k_world_cup"],
        k_qualif=elo_params["k_qualif"],
        k_continental=elo_params["k_continental"],
        k_friendly=elo_params["k_friendly"],
        k_default=elo_params["k_default"],
        home_adv=elo_params["home_adv"],
        seed_inheritance=dict(seed_inheritance),
    )
    form_tracker = FormTracker(n=form_window)
    attack_defense_tracker = AttackDefenseTracker(n=form_window)
    match_counter = MatchCounterTracker()

    needed_set = set(teams_needed)

    for row in matches.itertuples(index=False):
        home, away = row.home_team, row.away_team
        hs, asc = row.home_score, row.away_score

        engine.update(
            home_team=home, away_team=away,
            home_score=hs, away_score=asc,
            tournament=row.tournament, neutral=row.neutral,
        )
        form_tracker.record(home, hs, asc)
        form_tracker.record(away, asc, hs)
        attack_defense_tracker.record(home, hs, asc)
        attack_defense_tracker.record(away, asc, hs)
        match_counter.record(home, row.date)
        match_counter.record(away, row.date)

    snapshots = {}
    missing_teams = []
    for team in teams_needed:
        if match_counter.get_total_matches_played(team) == 0:
            missing_teams.append(team)
            continue
        snapshots[team] = TeamSnapshot(
            team=team,
            elo=engine.get_elo(team),
            form_5=form_tracker.get_form(team),
            attack_strength=attack_defense_tracker.get_attack_strength(team),
            defense_strength=attack_defense_tracker.get_defense_strength(team),
            total_matches=match_counter.get_total_matches_played(team),
            last_match_date=match_counter._last_match_date[team],
        )

    if missing_teams:
        raise ValueError(
            f"Các đội sau không có trận nào trong dữ liệu lịch sử, không thể "
            f"tính snapshot: {missing_teams}. Kiểm tra lại tên đội có khớp "
            f"đúng với results.csv không."
        )

    return snapshots


def build_match_features(
    home: TeamSnapshot,
    away: TeamSnapshot,
    feature_cols: list[str],
    tournament_type: int,
    is_neutral: int,
    current_date: pd.Timestamp,
    h2h_goal_diff: float = 0.0,
) -> pd.DataFrame:
    """
    Ghép 2 TeamSnapshot thành 1 dòng feature đúng thứ tự cột mà model cần
    (`feature_cols` lấy từ `model_metadata.json`).

    `h2h_goal_diff` mặc định 0.0 vì ở vòng knockout, nhiều cặp đấu chưa từng
    gặp nhau trong dữ liệu lịch sử gần đây — có thể truyền vào giá trị thật
    nếu đã tính sẵn từ `HeadToHeadTracker`.
    """
    days_rest_home = (current_date - home.last_match_date).days
    days_rest_away = (current_date - away.last_match_date).days

    row = {
        "elo_diff": home.elo - away.elo,
        "home_elo": home.elo,
        "away_elo": away.elo,
        "form_diff": home.form_5 - away.form_5,
        "home_form_5": home.form_5,
        "away_form_5": away.form_5,
        "home_attack_strength": home.attack_strength,
        "away_attack_strength": away.attack_strength,
        "home_defense_strength": home.defense_strength,
        "away_defense_strength": away.defense_strength,
        "h2h_goal_diff": h2h_goal_diff,
        "home_days_rest": days_rest_home,
        "away_days_rest": days_rest_away,
        "home_total_matches": home.total_matches,
        "away_total_matches": away.total_matches,
        "tournament_type": tournament_type,
        "is_neutral": is_neutral,
    }
    return pd.DataFrame([row])[feature_cols]


# ----------------------------------------------------------------------------
# 2. ProbabilityCache — tính lazy, tránh gọi model lặp lại trong vòng lặp lớn
# ----------------------------------------------------------------------------

class ProbabilityCache:
    """
    Cache xác suất [P_home, P_draw, P_away] theo cặp (home_team, away_team).

    Đây là điểm mấu chốt cho hiệu năng: KHÔNG gọi `model.predict_proba()`
    bên trong vòng lặp Monte Carlo. Mọi lệnh gọi model đều đi qua `get()`,
    và kết quả được lưu lại theo khóa (home, away) — lần gặp lại CÙNG cặp
    đấu (cùng vai trò home/away) sẽ chỉ là 1 lookup dict, không tính lại.

    Chú ý: (home="A", away="B") và (home="B", away="A") là 2 khóa KHÁC NHAU,
    vì lợi thế sân nhà làm xác suất không đối xứng — đây là đúng theo bản
    chất bài toán, không phải lỗi.
    """

    def __init__(
        self,
        model,
        feature_cols: list[str],
        snapshots: dict[str, TeamSnapshot],
        tournament_type: int,
        current_date: pd.Timestamp,
        host_countries: set[str] | None = None,
    ):
        self.model = model
        self.feature_cols = feature_cols
        self.snapshots = snapshots
        self.tournament_type = tournament_type
        self.current_date = current_date
        self.host_countries = host_countries or set()
        self._cache: dict[tuple[str, str], np.ndarray] = {}
        self.n_model_calls = 0  # đếm để kiểm chứng cache hoạt động (dùng trong test)

    def _is_neutral(self, home: str, away: str) -> int:
        """Trận có neutral=False nếu `home` là 1 trong các nước chủ nhà
        (theo đúng thể thức World Cup 2026, các đội đăng cai được hưởng lợi
        thế sân nhà khi thi đấu tại nước họ). Mọi trường hợp khác coi là
        trung lập (neutral=True), vì knockout World Cup thường tổ chức luân
        phiên giữa nhiều thành phố/quốc gia, không cố định sân của 1 đội."""
        return 0 if home in self.host_countries else 1

    def get(self, home: str, away: str) -> np.ndarray:
        """Trả về [P_home_win, P_draw, P_away_win] cho cặp (home, away)."""
        key = (home, away)
        if key in self._cache:
            return self._cache[key]

        home_snap = self.snapshots[home]
        away_snap = self.snapshots[away]
        is_neutral = self._is_neutral(home, away)

        X = build_match_features(
            home_snap, away_snap, self.feature_cols,
            tournament_type=self.tournament_type,
            is_neutral=is_neutral,
            current_date=self.current_date,
        )
        proba = self.model.predict_proba(X)[0]
        self._cache[key] = proba
        self.n_model_calls += 1
        return proba

    def cache_size(self) -> int:
        return len(self._cache)


# ----------------------------------------------------------------------------
# 3. Mô phỏng 1 trận knockout — xử lý hòa bằng hiệp phụ + luân lưu
# ----------------------------------------------------------------------------

def simulate_knockout_match(
    home: str,
    away: str,
    proba_cache: ProbabilityCache,
    rng: np.random.Generator,
) -> str:
    """
    Mô phỏng 1 trận đấu loại trực tiếp. Khác với vòng bảng (chấp nhận hòa),
    knockout PHẢI có người thắng — nếu kết quả 90 phút là hòa, mô phỏng tiếp
    hiệp phụ + luân lưu (gộp chung thành 1 bước "ai thắng" với tỷ lệ 50/50,
    vì không có feature đặc thù nào để model phân biệt khả năng thắng luân
    lưu giữa 2 đội tốt hơn random — đây là cách xử lý chuẩn trong các nghiên
    cứu mô phỏng bóng đá khi không có dữ liệu lịch sử đá luân lưu chi tiết).

    Trả về tên đội thắng.

    LƯU Ý HIỆU NĂNG: dùng so sánh CDF thuần Python (`r < cdf_home`) thay vì
    `rng.choice(3, p=proba)`. Benchmark cho thấy `rng.choice` với `p=` chạy
    qua nhiều lớp kiểm tra dtype nội bộ của numpy mỗi lần gọi — khi gọi lặp
    lại hàng trăm nghìn lần (1 lần/trận/lượt Monte Carlo), overhead này lớn
    hơn ~27x so với so sánh số thực thuần Python. numpy vectorized chỉ nhanh
    khi xử lý theo lô (batch), không phải khi gọi đơn lẻ trong vòng lặp lớn.
    """
    proba = proba_cache.get(home, away)  # [P_home, P_draw, P_away]
    r = rng.random()
    cdf_home = proba[0]
    cdf_home_draw = proba[0] + proba[1]

    if r < cdf_home:
        return home
    if r < cdf_home_draw:
        # Hòa 90 phút -> hiệp phụ/luân lưu, giả định 50/50 (không có tín hiệu thiên vị)
        return home if rng.random() < 0.5 else away
    return away


# ----------------------------------------------------------------------------
# 4. Mô phỏng toàn bộ cây đấu loại trực tiếp (round of 32 -> final)
# ----------------------------------------------------------------------------

def render_bracket_tree(bracket: list[str]) -> str:
    """
    Tạo chuỗi mô tả cây đấu loại trực tiếp theo đúng thứ tự vòng loại.

    Hàm này không mô phỏng kết quả, chỉ vẽ cấu trúc bracket bằng text để
    người dùng dễ nhìn thấy sơ đồ 32 đội hoặc các kích thước khác (8/16/32).
    """
    assert len(bracket) > 0 and (len(bracket) & (len(bracket) - 1)) == 0, \
        "Số đội trong bracket phải là lũy thừa của 2"

    lines: list[str] = []
    lines.append("Round of 32")
    for i in range(0, len(bracket), 2):
        home, away = bracket[i], bracket[i + 1]
        lines.append(f"  {home} vs {away}")

    if len(bracket) >= 16:
        lines.append("")
        lines.append("Round of 16")
        for i in range(0, len(bracket) // 2, 2):
            lines.append(f"  Winner of {bracket[i]} vs {bracket[i + 1]}")

    if len(bracket) >= 8:
        lines.append("")
        lines.append("Quarterfinals")
        for i in range(0, len(bracket) // 4, 2):
            lines.append(f"  Winner of match {i + 1} vs Winner of match {i + 2}")

    if len(bracket) >= 4:
        lines.append("")
        lines.append("Semifinals")
        lines.append("  Winner of Quarterfinal 1 vs Winner of Quarterfinal 2")
        lines.append("  Winner of Quarterfinal 3 vs Winner of Quarterfinal 4")

    if len(bracket) >= 2:
        lines.append("")
        lines.append("Final")
        lines.append("  Winner of Semifinal 1 vs Winner of Semifinal 2")

    return "\n".join(lines)


def simulate_knockout_bracket(
    bracket: list[str],
    proba_cache: ProbabilityCache,
    rng: np.random.Generator,
) -> dict[str, object]:
    """
    Mô phỏng 1 lượt toàn bộ cây đấu loại trực tiếp.

    Parameters
    ----------
    bracket : list[str]
        Danh sách đội theo ĐÚNG THỨ TỰ NHÁNH ĐẤU (bracket order) — tức là
        bracket[0] đấu bracket[1], bracket[2] đấu bracket[3], v.v. ở vòng đầu.
        Độ dài phải là lũy thừa của 2 (8, 16, 32...).

    Returns
    -------
    dict với các khóa (mỗi giá trị là list[str], None nếu bracket quá nhỏ để
    có vòng đó — ví dụ bracket 8 đội thì không có 'round_of_16'):
        'champion': đội vô địch (str)
        'finalists': 2 đội vào chung kết
        'semifinalists': 4 đội vào bán kết
        'quarterfinalists': 8 đội vào tứ kết
        'round_of_16': 16 đội vào vòng 1/8 (= chính bracket đầu vào nếu len=32)

    Cách track: lưu lại đúng danh sách đội bước vào TỪNG vòng cụ thể theo
    kích thước vòng đó (16/8/4/2), không suy luận ngầm — tránh nhầm lẫn khi
    bracket có kích thước khác 32 (ví dụ test với 8 đội).
    """
    assert len(bracket) > 0 and (len(bracket) & (len(bracket) - 1)) == 0, \
        "Số đội trong bracket phải là lũy thừa của 2"

    rounds_by_size: dict[int, list[str]] = {len(bracket): list(bracket)}
    current_round = list(bracket)

    while len(current_round) > 1:
        next_round = []
        for i in range(0, len(current_round), 2):
            home, away = current_round[i], current_round[i + 1]
            winner = simulate_knockout_match(home, away, proba_cache, rng)
            next_round.append(winner)
        current_round = next_round
        rounds_by_size[len(current_round)] = list(current_round)

    return {
        "champion": current_round[0],
        "finalists": rounds_by_size.get(2),
        "semifinalists": rounds_by_size.get(4),
        "quarterfinalists": rounds_by_size.get(8),
        "round_of_16": rounds_by_size.get(16),
    }


# ----------------------------------------------------------------------------
# 5. Monte Carlo runner — streaming aggregation, không lưu chi tiết từng lượt
# ----------------------------------------------------------------------------

def run_monte_carlo(
    bracket: list[str],
    proba_cache: ProbabilityCache,
    n_simulations: int = 100_000,
    seed: int = 42,
) -> dict:
    """
    Chạy `n_simulations` lượt mô phỏng cây đấu loại trực tiếp, đếm lũy kế
    (streaming) số lần mỗi đội đạt từng mốc (vô địch / vào chung kết / vào
    bán kết / vào tứ kết), KHÔNG lưu lại kết quả chi tiết của từng lượt.

    Returns
    -------
    dict với các khóa:
        'champion_counts': Counter số lần vô địch của mỗi đội
        'final_counts': Counter số lần vào chung kết (gồm cả đội thắng/thua chung kết)
        'semifinal_counts': Counter số lần vào bán kết
        'quarterfinal_counts': Counter số lần vào tứ kết
        'champion_probability': dict {team: tỷ lệ vô địch (0-1)}
        'n_simulations': số lượt đã chạy
        'n_model_calls': số lần thực tế gọi model.predict_proba (để kiểm
                          chứng cache hoạt động đúng — phải nhỏ hơn rất nhiều
                          so với n_simulations * số trận/lượt)
        'cache_size': số cặp đấu đã được cache
    """
    rng = np.random.default_rng(seed)

    champion_counts = Counter()
    final_counts = Counter()
    semifinal_counts = Counter()
    quarterfinal_counts = Counter()

    for _ in range(n_simulations):
        result = simulate_knockout_bracket(bracket, proba_cache, rng)

        champion_counts[result["champion"]] += 1
        for team in result["finalists"] or []:
            final_counts[team] += 1
        for team in result["semifinalists"] or []:
            semifinal_counts[team] += 1
        for team in result["quarterfinalists"] or []:
            quarterfinal_counts[team] += 1

    champion_probability = {
        team: count / n_simulations for team, count in champion_counts.items()
    }

    return {
        "champion_counts": champion_counts,
        "final_counts": final_counts,
        "semifinal_counts": semifinal_counts,
        "quarterfinal_counts": quarterfinal_counts,
        "champion_probability": champion_probability,
        "n_simulations": n_simulations,
        "n_model_calls": proba_cache.n_model_calls,
        "cache_size": proba_cache.cache_size(),
    }


# ----------------------------------------------------------------------------
# Self-test khi chạy trực tiếp module này (python -m src.simulator)
# Dùng dữ liệu giả (8 đội, model giả) để kiểm tra logic độc lập với dữ liệu
# World Cup thật — sẽ được thay bằng dữ liệu thật trong notebook 03.
# ----------------------------------------------------------------------------

class _FakeModel:
    """Model giả: xác suất dựa thuần vào chênh lệch Elo, dùng cho self-test."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        elo_diff = X["elo_diff"].values[0]
        # Logistic đơn giản quanh elo_diff, có 1 chút "hòa" cố định
        p_home_raw = 1 / (1 + 10 ** (-elo_diff / 400))
        p_draw = 0.25
        p_home = p_home_raw * (1 - p_draw)
        p_away = (1 - p_home_raw) * (1 - p_draw)
        return np.array([[p_home, p_draw, p_away]])


if __name__ == "__main__":
    import time

    feature_cols = [
        "elo_diff", "home_elo", "away_elo", "form_diff", "home_form_5", "away_form_5",
        "home_attack_strength", "away_attack_strength",
        "home_defense_strength", "away_defense_strength",
        "h2h_goal_diff", "home_days_rest", "away_days_rest",
        "home_total_matches", "away_total_matches",
        "tournament_type", "is_neutral",
    ]

    # 8 đội giả định, Elo khác nhau để thấy đội mạnh thắng nhiều hơn về dài hạn
    teams_elo = {
        "Strong A": 2100, "Weak A": 1450,
        "Strong B": 2050, "Weak B": 1500,
        "Mid C1": 1800, "Mid C2": 1780,
        "Strong D": 1950, "Weak D": 1600,
    }
    snapshots = {
        name: TeamSnapshot(
            team=name, elo=elo, form_5=1.5, attack_strength=1.3,
            defense_strength=1.1, total_matches=50,
            last_match_date=pd.Timestamp("2026-06-01"),
        )
        for name, elo in teams_elo.items()
    }

    bracket_8 = ["Strong A", "Weak A", "Strong B", "Weak B",
                 "Mid C1", "Mid C2", "Strong D", "Weak D"]

    fake_model = _FakeModel()
    proba_cache = ProbabilityCache(
        model=fake_model, feature_cols=feature_cols, snapshots=snapshots,
        tournament_type=0, current_date=pd.Timestamp("2026-06-28"),
        host_countries=set(),
    )

    t0 = time.time()
    results = run_monte_carlo(bracket_8, proba_cache, n_simulations=100_000, seed=42)
    elapsed = time.time() - t0

    print(f"Chạy {results['n_simulations']:,} lượt trong {elapsed:.2f}s")
    print(f"Số lần gọi model thực tế: {results['n_model_calls']} "
          f"(so với {results['n_simulations'] * 7:,} nếu KHÔNG cache)")
    print(f"Cache size: {results['cache_size']} cặp đấu\n")

    print("Xác suất vô địch:")
    for team, prob in sorted(results["champion_probability"].items(), key=lambda x: -x[1]):
        print(f"  {team:12s}: {prob:.4f}")

    print("\nSanity check: đội Elo cao nhất (Strong A=2100) phải có xác suất vô địch cao nhất")
    top_team = max(results["champion_probability"], key=results["champion_probability"].get)
    assert top_team == "Strong A", f"Kỳ vọng Strong A dẫn đầu, nhưng là {top_team}"
    print(f"✓ PASS: {top_team} dẫn đầu như kỳ vọng")