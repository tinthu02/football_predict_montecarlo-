"""
eda_report.py
=============
Sinh thống kê mô tả và biểu đồ EDA cho lịch sử trận đấu bóng đá quốc tế.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def build_eda_report(matches: pd.DataFrame, output_dir: str | Path | None = None) -> tuple[dict[str, Any], list[Path]]:
    """Tạo thống kê mô tả và 3 biểu đồ EDA cơ bản cho dataset trận đấu.

    Các output gồm:
    - thống kê mô tả: số trận, số đội, khoảng thời gian, phân bố loại giải đấu
    - biểu đồ phân phối Elo (nếu có cột `home_elo`/`away_elo`; nếu không thì dùng dữ liệu raw)
    - biểu đồ số trận theo năm
    - biểu đồ tỷ lệ thắng/hòa/thua sân nhà
    """
    df = matches.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        df = df.sort_values("date").reset_index(drop=True)

    summary: dict[str, Any] = {
        "match_count": int(len(df)),
        "team_count": int(len(set(df["home_team"]) | set(df["away_team"])) if {"home_team", "away_team"} <= set(df.columns) else 0),
        "date_min": df["date"].min() if "date" in df.columns else None,
        "date_max": df["date"].max() if "date" in df.columns else None,
        "tournament_distribution": {},
    }

    if "tournament" in df.columns:
        summary["tournament_distribution"] = (
            df["tournament"].fillna("Unknown").value_counts().sort_values(ascending=False).to_dict()
        )

    output_dir = Path(output_dir or Path("output/figures"))
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_paths: list[Path] = []

    if {"home_team", "away_team", "home_score", "away_score"} <= set(df.columns):
        df["home_result"] = pd.Series(
            ["home_win" if h > a else "draw" if h == a else "away_win" for h, a in zip(df["home_score"], df["away_score"])],
            index=df.index,
        )

    # Biểu đồ 1: phân phối Elo (ưu tiên cột Elo có sẵn, nếu không thì dùng 1500 làm mặc định)
    if {"home_elo", "away_elo"} <= set(df.columns):
        elo_values = pd.concat([df["home_elo"], df["away_elo"]], ignore_index=True)
    else:
        elo_values = pd.Series([1500.0] * len(df), name="elo")

    plt.figure(figsize=(8, 4.5))
    sns.histplot(elo_values.dropna(), kde=True, color="steelblue")
    plt.title("Phân phối Elo")
    plt.xlabel("Elo")
    plt.ylabel("Số trận")
    plt.tight_layout()
    elo_path = output_dir / "eda_elo_distribution.png"
    plt.savefig(elo_path, dpi=150)
    plt.close()
    figure_paths.append(elo_path)

    # Biểu đồ 2: số trận theo năm
    if "date" in df.columns:
        annual_counts = df["date"].dt.year.value_counts().sort_index()
        plt.figure(figsize=(10, 4.5))
        annual_counts.plot(kind="bar", color="seagreen")
        plt.title("Số trận theo năm")
        plt.xlabel("Năm")
        plt.ylabel("Số trận")
        plt.xticks(rotation=45)
        plt.tight_layout()
        yearly_path = output_dir / "eda_matches_by_year.png"
        plt.savefig(yearly_path, dpi=150)
        plt.close()
        figure_paths.append(yearly_path)

    # Biểu đồ 3: tỷ lệ thắng/hòa/thua sân nhà
    if "home_result" in df.columns:
        result_counts = df["home_result"].value_counts().reindex(["home_win", "draw", "away_win"]).fillna(0)
        result_pct = result_counts / result_counts.sum()
        plt.figure(figsize=(7, 4.5))
        result_pct.plot(kind="bar", color=["#4c78a8", "#f58518", "#54a24b"])
        plt.title("Tỷ lệ thắng/hòa/thua khi đá sân nhà")
        plt.xlabel("Kết quả")
        plt.ylabel("Tỷ lệ")
        plt.xticks(rotation=0)
        plt.tight_layout()
        home_result_path = output_dir / "eda_home_result_distribution.png"
        plt.savefig(home_result_path, dpi=150)
        plt.close()
        figure_paths.append(home_result_path)

    return summary, figure_paths
