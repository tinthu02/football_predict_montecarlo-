"""
data_preprocessing.py
======================
Tiền xử lý dữ liệu thô (results.csv) và tạo bộ feature cho bước Machine
Learning, dùng Elo engine từ `elo_engine.py`.

Điểm thiết kế quan trọng: TẤT CẢ feature theo thời gian (Elo, phong độ, sức
mạnh công/thủ, head-to-head, số ngày nghỉ, số trận đã đá) được tính trong
CÙNG MỘT vòng lặp duyệt qua lịch sử trận đấu theo thời gian. Mỗi đội (hoặc mỗi
cặp đội, với head-to-head) có một cấu trúc state riêng (deque/dict) được đọc
TRƯỚC rồi cập nhật SAU khi xử lý trận đấu đó. Nhờ vậy độ phức tạp tổng thể vẫn
là O(n) thay vì O(n²) như cách lọc lại DataFrame mỗi lần gọi (cách làm trong
bản demo ban đầu ở notebook, chỉ chấp nhận được trên mẫu nhỏ).
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .elo_engine import (
    DEFAULT_ELO,
    SEED_INHERITANCE,
    V2_PARAMS,
    EloEngine,
)

# ----------------------------------------------------------------------------
# Đường dẫn mặc định (tương đối theo cấu trúc project chuẩn)
# ----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ----------------------------------------------------------------------------
# 1. Load & làm sạch dữ liệu thô
# ----------------------------------------------------------------------------

def load_results(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load results.csv, parse ngày (format='mixed' vì dữ liệu gốc có vài dòng
    lệch định dạng), loại các trận thiếu tỷ số, sort theo thời gian.
    """
    df = pd.read_csv(raw_dir / "results.csv")
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 2. Loại giải đấu — gom nhóm thành 5 nhóm chính (dùng chung logic với K-factor)
# ----------------------------------------------------------------------------

#: Mã số nhóm giải đấu, dùng làm feature categorical đơn giản cho ML.
#: Gom nhóm theo đúng logic phân loại K-factor trong elo_engine (World Cup /
#: Continental / Qualifiers / Friendly / Others) để nhất quán giữa 2 module.
TOURNAMENT_TYPE_LABELS = {
    0: "world_cup",
    1: "continental",
    2: "qualifiers",
    3: "friendly",
    4: "others",
}

_CONTINENTAL_KEYWORDS = (
    "euro", "copa am", "african cup of nations", "afc asian cup",
    "gold cup", "confederations cup", "nations league",
)


def get_tournament_type(tournament: str) -> int:
    """
    Map tên giải đấu (cột `tournament` trong results.csv) sang 1 trong 5 nhóm:
        0 = World Cup (chung kết)
        1 = Continental Cup (Euro, Copa America, AFCON, Asian Cup, Nations League...)
        2 = Qualifiers (vòng loại của MỌI giải, kể cả World Cup/Euro/AFCON...)
        3 = Friendly (giao hữu)
        4 = Others (các giải nhỏ/khu vực còn lại)
    """
    t = tournament.lower()
    if "world cup" in t and "qualif" not in t:
        return 0
    if "qualif" in t:
        return 2
    if any(kw in t for kw in _CONTINENTAL_KEYWORDS) and "qualif" not in t:
        return 1
    if "friendly" in t:
        return 3
    return 4


# ----------------------------------------------------------------------------
# 3. Phong độ gần đây (điểm số) — deque(maxlen=N), O(1) mỗi lượt
# ----------------------------------------------------------------------------

def _match_points(goals_for: int, goals_against: int) -> int:
    """Điểm số theo thang bóng đá chuẩn: thắng=3, hòa=1, thua=0."""
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


class FormTracker:
    """
    Theo dõi phong độ N trận gần nhất của mọi đội bằng deque(maxlen=N).

    Dùng `get_form(team)` để lấy điểm phong độ trung bình TRƯỚC khi cập nhật
    trận hiện tại, rồi gọi `record(team, goals_for, goals_against)` SAU khi đã
    lấy form — đảm bảo form luôn phản ánh đúng "trước trận đấu này", không bị
    leak thông tin của chính trận đang xét (tránh data leakage khi dùng làm
    feature cho mô hình ML).
    """

    def __init__(self, n: int = 5, default_form: float = 1.5):
        self.n = n
        self.default_form = default_form  # giá trị giả định khi chưa có lịch sử
        self._history: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=n))

    def get_form(self, team: str) -> float:
        hist = self._history[team]
        if not hist:
            return self.default_form
        return float(np.mean(hist))

    def record(self, team: str, goals_for: int, goals_against: int) -> None:
        self._history[team].append(_match_points(goals_for, goals_against))


# ----------------------------------------------------------------------------
# 4. Sức mạnh công/thủ (attack/defense strength) — deque riêng cho gf, ga
# ----------------------------------------------------------------------------

class AttackDefenseTracker:
    """
    Theo dõi số bàn ghi được (attack) và số bàn thua (defense) trung bình
    trong N trận gần nhất của mỗi đội — cùng cơ chế deque(maxlen=N) như
    FormTracker, đảm bảo O(1) mỗi lượt đọc/ghi.

    `attack_strength` cao = ghi nhiều bàn gần đây; `defense_strength` THẤP =
    hàng thủ chắc (ít bàn thua) — giữ nguyên đơn vị "số bàn thua trung bình"
    để dễ diễn giải, không đảo dấu.
    """

    def __init__(self, n: int = 5, default_goals: float = 1.0):
        self.n = n
        self.default_goals = default_goals
        self._goals_for: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=n))
        self._goals_against: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=n))

    def get_attack_strength(self, team: str) -> float:
        hist = self._goals_for[team]
        if not hist:
            return self.default_goals
        return float(np.mean(hist))

    def get_defense_strength(self, team: str) -> float:
        hist = self._goals_against[team]
        if not hist:
            return self.default_goals
        return float(np.mean(hist))

    def record(self, team: str, goals_for: int, goals_against: int) -> None:
        self._goals_for[team].append(goals_for)
        self._goals_against[team].append(goals_against)


# ----------------------------------------------------------------------------
# 5. Đối đầu trực tiếp (head-to-head) — dict theo cặp đội (unordered key)
# ----------------------------------------------------------------------------

def _pair_key(team_a: str, team_b: str) -> tuple[str, str]:
    """Khóa không phân biệt thứ tự (A,B) == (B,A) -> luôn sort để tra cứu nhất quán."""
    return tuple(sorted((team_a, team_b)))


class HeadToHeadTracker:
    """
    Theo dõi hiệu số bàn thắng-bại (goal difference) của các lần đối đầu trực
    tiếp trước đó giữa MỌI cặp đội, dùng deque(maxlen=N) theo từng cặp.

    Giá trị trả về `get_h2h_goal_diff(home, away)` luôn được tính theo góc
    nhìn của `home` (dương nghĩa là `home` thường thắng `away` trong N lần gặp
    gần nhất, kể cả những lần `home` đá sân khách trong các trận quá khứ).
    """

    def __init__(self, n: int = 5, default_diff: float = 0.0):
        self.n = n
        self.default_diff = default_diff
        # Lưu (gf - ga) theo góc nhìn của đội đứng "đầu tiên" trong key đã sort
        self._history: dict[tuple[str, str], deque[int]] = defaultdict(lambda: deque(maxlen=n))

    def get_h2h_goal_diff(self, home: str, away: str) -> float:
        key = _pair_key(home, away)
        hist = self._history[key]
        if not hist:
            return self.default_diff
        avg_diff_for_first_team = float(np.mean(hist))
        # Nếu home chính là "đội đầu tiên" trong key đã sort thì giữ nguyên dấu,
        # ngược lại phải đảo dấu (vì hist lưu theo góc nhìn đội đầu tiên trong key)
        first_team = key[0]
        return avg_diff_for_first_team if home == first_team else -avg_diff_for_first_team

    def record(self, home: str, away: str, home_score: int, away_score: int) -> None:
        key = _pair_key(home, away)
        first_team = key[0]
        diff_for_home = home_score - away_score
        diff_for_first_team = diff_for_home if home == first_team else -diff_for_home
        self._history[key].append(diff_for_first_team)


# ----------------------------------------------------------------------------
# 6. Số ngày nghỉ & tổng số trận đã đá — dict đơn giản, O(1) mỗi lượt
# ----------------------------------------------------------------------------

class MatchCounterTracker:
    """Theo dõi ngày trận gần nhất và tổng số trận đã đá của mỗi đội."""

    def __init__(self, default_days_rest: float = 30.0):
        self.default_days_rest = default_days_rest
        self._last_match_date: dict[str, pd.Timestamp] = {}
        self._match_count: dict[str, int] = defaultdict(int)

    def get_days_since_last_match(self, team: str, current_date: pd.Timestamp) -> float:
        last_date = self._last_match_date.get(team)
        if last_date is None:
            return self.default_days_rest  # chưa từng thi đấu -> coi như "đã nghỉ đủ"
        return (current_date - last_date).days

    def get_total_matches_played(self, team: str) -> int:
        return self._match_count.get(team, 0)

    def record(self, team: str, match_date: pd.Timestamp) -> None:
        self._last_match_date[team] = match_date
        self._match_count[team] += 1


# ----------------------------------------------------------------------------
# 7. Vòng lặp chính: tính tất cả feature theo thời gian trong MỘT lượt O(n)
# ----------------------------------------------------------------------------

def build_features(
    matches: pd.DataFrame,
    elo_params: dict | None = None,
    seed_inheritance: dict[str, str] | None = None,
    form_window: int = 5,
    h2h_window: int = 5,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """
    Duyệt qua toàn bộ lịch sử trận đấu MỘT LẦN (O(n)), đồng thời cập nhật:
      - Elo của 2 đội (qua EloEngine)
      - phong độ N trận gần nhất (qua FormTracker)
      - sức mạnh công/thủ N trận gần nhất (qua AttackDefenseTracker)
      - hiệu số đối đầu trực tiếp N lần gần nhất (qua HeadToHeadTracker)
      - số ngày nghỉ & tổng số trận đã đá (qua MatchCounterTracker)

    và ghi lại feature của mỗi trận dựa trên giá trị NGAY TRƯỚC trận đó (tránh
    leak thông tin từ chính trận đang xét).

    Parameters
    ----------
    matches : pd.DataFrame
        Output của `load_results()` — đã sort theo date, không còn NaN score.
    elo_params : dict, optional
        Bộ tham số Elo. Mặc định dùng V2_PARAMS (đã hiệu chỉnh).
    seed_inheritance : dict, optional
        Mặc định dùng SEED_INHERITANCE.
    form_window : int
        Số trận gần nhất dùng để tính phong độ & sức mạnh công/thủ (mặc định 5).
    h2h_window : int
        Số lần đối đầu trực tiếp gần nhất dùng để tính head-to-head (mặc định 5).

    Returns
    -------
    features_df : pd.DataFrame
        Một dòng / trận. Các cột chính:
        date, home_team, away_team, tournament, tournament_type, neutral,
        home_score, away_score,
        home_elo, away_elo, elo_diff,
        home_form_5, away_form_5, form_diff,
        home_attack_strength, away_attack_strength,
        home_defense_strength, away_defense_strength,
        h2h_goal_diff,
        home_days_rest, away_days_rest,
        home_total_matches, away_total_matches,
        is_neutral, result (home_win/draw/away_win)
    elo_final : dict[str, float]
        Elo cuối cùng của mọi đội (tính tới trận cuối trong `matches`).
    elo_history_df : pd.DataFrame
        Lịch sử Elo đầy đủ trước/sau mỗi trận — dùng để vẽ biểu đồ hoặc audit lại.
    """
    elo_params = elo_params or V2_PARAMS
    seed_inheritance = seed_inheritance if seed_inheritance is not None else SEED_INHERITANCE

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
    h2h_tracker = HeadToHeadTracker(n=h2h_window)
    match_counter = MatchCounterTracker()

    feature_rows = []
    elo_history_rows = []

    for row in matches.itertuples(index=False):
        home, away = row.home_team, row.away_team
        hs, asc = row.home_score, row.away_score
        date = row.date

        # --- Lấy mọi feature TRƯỚC trận (đây mới là feature hợp lệ cho ML) ---
        elo_home_pre = engine.get_elo(home)
        elo_away_pre = engine.get_elo(away)
        form_home_pre = form_tracker.get_form(home)
        form_away_pre = form_tracker.get_form(away)
        attack_home_pre = attack_defense_tracker.get_attack_strength(home)
        attack_away_pre = attack_defense_tracker.get_attack_strength(away)
        defense_home_pre = attack_defense_tracker.get_defense_strength(home)
        defense_away_pre = attack_defense_tracker.get_defense_strength(away)
        h2h_diff_pre = h2h_tracker.get_h2h_goal_diff(home, away)
        days_rest_home = match_counter.get_days_since_last_match(home, date)
        days_rest_away = match_counter.get_days_since_last_match(away, date)
        total_matches_home = match_counter.get_total_matches_played(home)
        total_matches_away = match_counter.get_total_matches_played(away)

        # --- Xác định nhãn kết quả ---
        if hs > asc:
            result = "home_win"
        elif hs < asc:
            result = "away_win"
        else:
            result = "draw"

        feature_rows.append({
            "date": date,
            "home_team": home,
            "away_team": away,
            "tournament": row.tournament,
            "tournament_type": get_tournament_type(row.tournament),
            "neutral": row.neutral,
            "home_score": hs,
            "away_score": asc,
            "home_elo": elo_home_pre,
            "away_elo": elo_away_pre,
            "elo_diff": elo_home_pre - elo_away_pre,
            "home_form_5": form_home_pre,
            "away_form_5": form_away_pre,
            "form_diff": form_home_pre - form_away_pre,
            "home_attack_strength": attack_home_pre,
            "away_attack_strength": attack_away_pre,
            "home_defense_strength": defense_home_pre,
            "away_defense_strength": defense_away_pre,
            "h2h_goal_diff": h2h_diff_pre,
            "home_days_rest": days_rest_home,
            "away_days_rest": days_rest_away,
            "home_total_matches": total_matches_home,
            "away_total_matches": total_matches_away,
            "is_neutral": int(row.neutral),
            "result": result,
        })

        # --- Cập nhật mọi tracker SAU khi đã lấy feature (đúng thứ tự, tránh leak) ---
        elo_home_post, elo_away_post = engine.update(
            home_team=home, away_team=away,
            home_score=hs, away_score=asc,
            tournament=row.tournament, neutral=row.neutral,
        )
        form_tracker.record(home, hs, asc)
        form_tracker.record(away, asc, hs)
        attack_defense_tracker.record(home, hs, asc)
        attack_defense_tracker.record(away, asc, hs)
        h2h_tracker.record(home, away, hs, asc)
        match_counter.record(home, date)
        match_counter.record(away, date)

        elo_history_rows.append({
            "date": date, "home_team": home, "away_team": away,
            "home_elo_pre": elo_home_pre, "away_elo_pre": elo_away_pre,
            "home_elo_post": elo_home_post, "away_elo_post": elo_away_post,
        })

    features_df = pd.DataFrame(feature_rows)
    elo_history_df = pd.DataFrame(elo_history_rows)
    return features_df, engine.current_ratings(), elo_history_df


# ----------------------------------------------------------------------------
# 8. Pipeline tiện ích: chạy toàn bộ từ raw -> processed, lưu file
# ----------------------------------------------------------------------------

def run_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    elo_params: dict | None = None,
    seed_inheritance: dict[str, str] | None = None,
    form_window: int = 5,
    h2h_window: int = 5,
    save: bool = True,
) -> pd.DataFrame:
    """
    Chạy toàn bộ pipeline: load raw -> build features -> (tùy chọn) lưu ra
    `data/processed/final_features.csv`.

    Trả về features_df để dùng tiếp trong notebook/script khác mà không cần
    đọc lại file CSV.
    """
    matches = load_results(raw_dir)
    features_df, elo_final, elo_history_df = build_features(
        matches, elo_params=elo_params,
        seed_inheritance=seed_inheritance,
        form_window=form_window, h2h_window=h2h_window,
    )

    if save:
        processed_dir.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(processed_dir / "final_features.csv", index=False)

    return features_df


# ----------------------------------------------------------------------------
# Kiểm tra nhanh khi chạy trực tiếp module này (python -m src.data_preprocessing)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    t0 = time.time()
    features_df = run_pipeline()
    elapsed = time.time() - t0

    print(f"Đã tạo {len(features_df)} dòng feature trong {elapsed:.1f}s")
    print(f"\nCác cột: {list(features_df.columns)}")
    print(f"\n5 dòng cuối:")
    print(features_df.tail()[
        ["date", "home_team", "away_team", "elo_diff", "form_diff",
         "h2h_goal_diff", "home_days_rest", "result"]
    ])
    print(f"\nPhân phối kết quả:")
    print(features_df["result"].value_counts(normalize=True).round(3))
    print(f"\nPhân phối tournament_type:")
    print(features_df["tournament_type"].value_counts())