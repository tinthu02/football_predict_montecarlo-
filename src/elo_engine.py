"""
elo_engine.py
=============
Engine tính điểm Elo cho các đội tuyển bóng đá quốc gia, dựa theo quy ước của
eloratings.net (World Football Elo Ratings), với K-factor đã được hiệu chỉnh
(v2) qua grid-search so sánh với dữ liệu scrape thật từ eloratings.net.

Xem chi tiết quá trình hiệu chỉnh tại notebooks/01_eda_and_elo.ipynb (mục 7).

Module này CHỈ chịu trách nhiệm tính Elo — không biết gì về việc tạo feature
cho ML (phần đó nằm ở data_preprocessing.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Cấu hình mặc định
# ----------------------------------------------------------------------------

DEFAULT_ELO = 1500.0

#: Bộ tham số "v1" — công thức gốc theo đúng quy ước công khai của eloratings.net
#: (K-factor cho mỗi loại giải đấu). Giữ lại để đối chiếu/tái lập kết quả cũ.
#: LƯU Ý: k_qualif=40 và k_default=30 (không phải 30/40 như phiên bản trước) — đây là
#: đúng quy ước gốc: K=40 cho vòng loại World Cup/giải lục địa và các giải lớn khác,
#: K=30 cho MỌI giải đấu còn lại. Bản trước bị đảo ngược 2 giá trị này do nhầm lẫn khi
#: chuyển thể từ mô tả sang code — đã phát hiện và sửa qua đối chiếu lại với tài liệu
#: gốc eloratings.net/about (xem notebooks/01_eda_and_elo.ipynb, mục 7.4).
V1_PARAMS = dict(
    k_world_cup=60,
    k_qualif=40,
    k_continental=50,
    k_friendly=20,
    k_default=30,
    home_adv=100.0,
)

#: Bộ tham số "v2" — đã hiệu chỉnh bằng grid-search (scale ≈ 0.7 so với v1) để
#: khớp tốt hơn với dữ liệu Elo thật scrape từ eloratings.net (MAE 87.4 -> 74.4
#: trên giai đoạn 2010-2025, đo trên các đội có >=20 lần xuất hiện trong dữ
#: liệu tham chiếu). Đây là bộ tham số DÙNG CHÍNH THỨC cho pipeline ML.
#: TODO: các giá trị dưới đây được grid-search TRƯỚC KHI sửa lỗi đảo ngược
#: k_qualif/k_default ở V1_PARAMS (xem ghi chú phía trên). Vì grid-search scale
#: trực tiếp từ V1_PARAMS làm baseline, cần CHẠY LẠI mục 7.4 trong
#: notebooks/01_eda_and_elo.ipynb với baseline đã sửa để xác nhận lại scale tối
#: ưu và MAE — các con số 42/21/35/14/28 và MAE=74.4 bên dưới có thể thay đổi.
V2_PARAMS = dict(
    k_world_cup=42,
    k_qualif=21,
    k_continental=35,
    k_friendly=14,
    k_default=28,
    home_adv=100.0,
)

#: Quốc gia mới kế thừa Elo của quốc gia tiền nhiệm tại lần xuất hiện đầu tiên,
#: thay vì bắt đầu lại từ DEFAULT_ELO. Chỉ áp dụng cho trường hợp tách quốc gia
#: "sạch" (không chồng lấp thời gian) — xem giải thích đầy đủ trong
#: notebooks/01_eda_and_elo.ipynb (mục 3). Yugoslavia/Soviet Union KHÔNG được
#: seed vì các đội kế thừa đã có lịch sử thi đấu riêng từ trước khi tách.
SEED_INHERITANCE = {
    "Czech Republic": "Czechoslovakia",
    "Slovakia": "Czechoslovakia",
}


# ----------------------------------------------------------------------------
# Các hàm công thức Elo thuần (pure functions) — dễ test độc lập
# ----------------------------------------------------------------------------

def expected_score(elo_a: float, elo_b: float) -> float:
    """Xác suất thắng kỳ vọng của A trước B theo công thức Elo chuẩn."""
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))


def goal_diff_multiplier(goal_diff: int) -> float:
    """Hệ số khuếch đại theo chênh lệch tỷ số, theo đúng quy ước eloratings.net."""
    if goal_diff <= 1:
        return 1.0
    elif goal_diff == 2:
        return 1.5
    return (11 + goal_diff) / 8


def get_k_factor(
    tournament: str,
    k_world_cup: int,
    k_qualif: int,
    k_continental: int,
    k_friendly: int,
    k_default: int,
) -> int:
    """Xác định K-factor theo loại giải đấu (tên cột `tournament` trong results.csv)."""
    t = tournament.lower()
    if "world cup" in t and "qualif" not in t:
        return k_world_cup
    if "qualif" in t:
        return k_qualif
    continental_keywords = (
        "euro", "copa am", "african cup of nations", "afc asian cup",
        "gold cup", "confederations cup", "nations league",
    )
    if any(kw in t for kw in continental_keywords) and "qualif" not in t:
        return k_continental
    if "friendly" in t:
        return k_friendly
    return k_default


def match_outcome(home_score: int, away_score: int) -> tuple[float, float]:
    """Trả về (actual_home, actual_away) theo thang 1/0.5/0 dùng cho công thức Elo."""
    if home_score > away_score:
        return 1.0, 0.0
    if home_score < away_score:
        return 0.0, 1.0
    return 0.5, 0.5


# ----------------------------------------------------------------------------
# Elo Engine — vòng lặp simulation chính
# ----------------------------------------------------------------------------

@dataclass
class EloEngine:
    """
    Engine Elo có trạng thái (stateful): giữ điểm Elo hiện tại của mọi đội và
    cập nhật tuần tự khi feed từng trận đấu vào.

    Dùng EloEngine khi cần Elo "theo thời gian thực" trong một vòng lặp lớn
    hơn (ví dụ: vừa tính Elo vừa tính phong độ trong cùng 1 lượt duyệt dữ liệu
    — xem `data_preprocessing.py`). Nếu chỉ cần chạy Elo cho toàn bộ lịch sử
    một lần và lấy kết quả, dùng hàm tiện ích `run_elo_simulation()` ở dưới.

    Parameters
    ----------
    k_world_cup, k_qualif, k_continental, k_friendly, k_default : int
        K-factor cho từng loại giải đấu.
    home_adv : float
        Số điểm cộng vào Elo đội nhà khi tính expected score (chỉ áp dụng khi
        trận đấu không diễn ra ở sân trung lập).
    seed_inheritance : dict[str, str]
        Mapping {đội_mới: đội_cũ} — đội mới kế thừa Elo của đội cũ tại lần
        xuất hiện đầu tiên thay vì bắt đầu từ DEFAULT_ELO.
    default_elo : float
        Elo khởi điểm cho đội chưa từng thi đấu (và không có trong seed_inheritance).
    """

    k_world_cup: int = V2_PARAMS["k_world_cup"]
    k_qualif: int = V2_PARAMS["k_qualif"]
    k_continental: int = V2_PARAMS["k_continental"]
    k_friendly: int = V2_PARAMS["k_friendly"]
    k_default: int = V2_PARAMS["k_default"]
    home_adv: float = V2_PARAMS["home_adv"]
    seed_inheritance: dict[str, str] = field(default_factory=dict)
    default_elo: float = DEFAULT_ELO

    _elo: dict[str, float] = field(default_factory=dict, repr=False)
    _seeded: set[str] = field(default_factory=set, repr=False)

    def get_elo(self, team: str) -> float:
        """Lấy Elo hiện tại của 1 đội (áp dụng seed inheritance nếu là lần đầu xuất hiện)."""
        if team not in self._elo and team in self.seed_inheritance and team not in self._seeded:
            source = self.seed_inheritance[team]
            self._elo[team] = self._elo.get(source, self.default_elo)
            self._seeded.add(team)
        return self._elo.get(team, self.default_elo)

    def _k_factor(self, tournament: str) -> int:
        return get_k_factor(
            tournament,
            self.k_world_cup, self.k_qualif, self.k_continental,
            self.k_friendly, self.k_default,
        )

    def update(
        self,
        home_team: str,
        away_team: str,
        home_score: int,
        away_score: int,
        tournament: str,
        neutral: bool,
    ) -> tuple[float, float]:
        """
        Cập nhật Elo sau 1 trận đấu. Trả về (home_elo_post, away_elo_post).
        """
        elo_home = self.get_elo(home_team)
        elo_away = self.get_elo(away_team)

        adj_home = elo_home if neutral else elo_home + self.home_adv
        exp_home = expected_score(adj_home, elo_away)
        exp_away = 1.0 - exp_home

        actual_home, actual_away = match_outcome(home_score, away_score)

        k = self._k_factor(tournament)
        gm = goal_diff_multiplier(abs(home_score - away_score))

        new_elo_home = elo_home + k * gm * (actual_home - exp_home)
        new_elo_away = elo_away + k * gm * (actual_away - exp_away)

        self._elo[home_team] = new_elo_home
        self._elo[away_team] = new_elo_away

        return new_elo_home, new_elo_away

    def current_ratings(self) -> dict[str, float]:
        """Snapshot Elo hiện tại của mọi đội đã từng xuất hiện."""
        return dict(self._elo)


# ----------------------------------------------------------------------------
# Hàm tiện ích: chạy Elo cho toàn bộ lịch sử 1 lần, trả về kết quả + lịch sử đầy đủ
# ----------------------------------------------------------------------------

def run_elo_simulation(
    matches: pd.DataFrame,
    params: dict | None = None,
    seed_inheritance: dict[str, str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Chạy Elo tuần tự qua toàn bộ lịch sử trận đấu.

    Parameters
    ----------
    matches : pd.DataFrame
        Đã sort theo `date`, có các cột: home_team, away_team, home_score,
        away_score, tournament, neutral.
    params : dict, optional
        Bộ tham số K-factor + home_adv. Mặc định dùng V2_PARAMS (bộ đã hiệu
        chỉnh). Dùng V1_PARAMS nếu muốn tái lập kết quả gốc.
    seed_inheritance : dict, optional
        Mapping kế thừa Elo cho các đội tách quốc gia. Mặc định dùng
        SEED_INHERITANCE (chỉ Czechoslovakia -> Czech Republic/Slovakia).

    Returns
    -------
    elo_final : dict[str, float]
        Elo hiện tại của mọi đội, tính tới trận cuối cùng trong `matches`.
    history_df : pd.DataFrame
        Lịch sử Elo trước/sau mỗi trận — dùng để vẽ biểu đồ hoặc tạo feature.
        Cột: date, home_team, away_team, tournament, neutral, home_score,
        away_score, home_elo_pre, away_elo_pre, home_elo_post, away_elo_post,
        exp_home, k_factor.
    """
    params = params or V2_PARAMS
    seed_inheritance = seed_inheritance if seed_inheritance is not None else SEED_INHERITANCE

    engine = EloEngine(
        k_world_cup=params["k_world_cup"],
        k_qualif=params["k_qualif"],
        k_continental=params["k_continental"],
        k_friendly=params["k_friendly"],
        k_default=params["k_default"],
        home_adv=params["home_adv"],
        seed_inheritance=dict(seed_inheritance),
    )

    history_rows = []
    for row in matches.itertuples(index=False):
        elo_home_pre = engine.get_elo(row.home_team)
        elo_away_pre = engine.get_elo(row.away_team)

        elo_home_post, elo_away_post = engine.update(
            home_team=row.home_team,
            away_team=row.away_team,
            home_score=row.home_score,
            away_score=row.away_score,
            tournament=row.tournament,
            neutral=row.neutral,
        )

        adj_home = elo_home_pre if row.neutral else elo_home_pre + engine.home_adv
        exp_home = expected_score(adj_home, elo_away_pre)

        history_rows.append({
            "date": row.date,
            "home_team": row.home_team,
            "away_team": row.away_team,
            "tournament": row.tournament,
            "neutral": row.neutral,
            "home_score": row.home_score,
            "away_score": row.away_score,
            "home_elo_pre": elo_home_pre,
            "away_elo_pre": elo_away_pre,
            "home_elo_post": elo_home_post,
            "away_elo_post": elo_away_post,
            "exp_home": exp_home,
            "k_factor": engine._k_factor(row.tournament),
        })

    history_df = pd.DataFrame(history_rows)
    return engine.current_ratings(), history_df


# ----------------------------------------------------------------------------
# Kiểm tra nhanh khi chạy trực tiếp module này (python -m src.elo_engine)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    from pathlib import Path

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    results = pd.read_csv(raw_dir / "results.csv")
    results["date"] = pd.to_datetime(results["date"], format="mixed")
    results = results.dropna(subset=["home_score", "away_score"]).copy()
    results["home_score"] = results["home_score"].astype(int)
    results["away_score"] = results["away_score"].astype(int)
    results = results.sort_values("date").reset_index(drop=True)

    elo_final, history_df = run_elo_simulation(results)

    print(f"Tổng số đội có Elo: {len(elo_final)}")
    print(f"Elo trung bình: {np.mean(list(elo_final.values())):.2f}")
    print("\nTop 10 Elo hiện tại:")
    print(pd.Series(elo_final).sort_values(ascending=False).head(10).round(1))
