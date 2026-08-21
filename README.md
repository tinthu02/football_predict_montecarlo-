# Ứng dụng Học Máy trong Dự đoán Kết quả FIFA World Cup 2026

Đồ án môn Học Máy: xây dựng hệ thống Elo Rating từ đầu, huấn luyện và so sánh 4 mô hình
học máy (Logistic Regression, KNN, Random Forest, XGBoost) để dự đoán xác suất kết quả
trận đấu bóng đá quốc tế, sau đó dùng mô phỏng Monte Carlo để ước lượng xác suất vô địch
của các đội tại World Cup 2026.

## Tổng quan quy trình

Pipeline đầy đủ từ dữ liệu thô đến dự đoán kết quả World Cup 2026.

```mermaid
flowchart TD
    A["Dữ liệu thô<br/>results.csv + dữ liệu scrape"] --> B["1. Elo Engine<br/>src/elo_engine.py"]
    B --> C["2. Feature Engineering<br/>src/data_preprocessing.py"]
    C --> D["3. Huấn luyện mô hình ML<br/>notebooks/02_ml_modeling.ipynb"]
    D --> E["4. Dự đoán xác suất trận đấu<br/>XGBoost / Logistic / RF / KNN"]
    E --> F["5. Monte Carlo Simulator<br/>src/simulator.py"]
    F --> G["6. Kết quả vòng knockout<br/>output/predictions_wc2026.csv"]
```

### Kiến trúc hệ thống theo tầng

- Tầng dữ liệu: đọc và làm sạch lịch sử trận đấu, đồng thời xây dựng Elo và các feature theo thời gian.
- Tầng học máy: huấn luyện nhiều mô hình để dự đoán xác suất thắng/hòa/thua của từng trận đấu.
- Tầng mô phỏng: dùng Monte Carlo để chạy hàng chục nghìn vòng giải đấu giả lập và ước lượng khả năng vô địch.

### Báo cáo EDA nhanh

Bạn có thể tạo ngay thống kê mô tả và 3 biểu đồ EDA cơ bản bằng lệnh sau:

```bash
python -c "from pathlib import Path; from src.eda_report import build_eda_report; import pandas as pd; df = pd.read_csv('data/raw/results.csv'); summary, figures = build_eda_report(df, output_dir=Path('output/figures')); print(summary)"
```

Các file hình ảnh sẽ được sinh ra tại `output/figures/`:
- `eda_elo_distribution.png`
- `eda_matches_by_year.png`
- `eda_home_result_distribution.png`

## Cấu trúc thư mục

```
football_predict_montecarlo/
├── data/
│   ├── raw/                  # Dữ liệu gốc (Kaggle + eloratings.net scraped)
│   └── processed/            # Elo history, final_features.csv
├── notebooks/
│   ├── 01_eda_and_elo.ipynb      # EDA, xây dựng & hiệu chỉnh Elo Rating
│   ├── 02_ml_modeling.ipynb      # Feature engineering, huấn luyện & so sánh 4 mô hình
│   └── 03_monte_carlo.ipynb      # Mô phỏng Monte Carlo World Cup 2026
├── src/
│   ├── __init__.py             # export gộp API của package
│   ├── elo_engine.py          # Elo Rating Engine (công thức, K-factor, seed inheritance)
│   ├── data_preprocessing.py  # Tạo đặc trưng cho ML (tối ưu O(n))
│   └── simulator.py           # Cache xác suất + mô phỏng Monte Carlo knockout
├── tests/
│   ├── __init__.py
│   └── test_elo_and_features.py   # 23 unit test cho elo_engine, data_preprocessing, simulator
├── models/                    # Mô hình đã huấn luyện (.pkl) + metadata
├── output/
│   ├── figures/               # Biểu đồ (EDA, so sánh Elo, SHAP, kết quả Monte Carlo...)
│   └── predictions_wc2026.csv # Xác suất vô địch của từng đội
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cách chạy

Chạy theo đúng thứ tự (mỗi notebook phụ thuộc output của notebook trước):

1. **`notebooks/01_eda_and_elo.ipynb`** — khám phá dữ liệu, xây dựng Elo Rating Engine,
   đối chiếu và hiệu chỉnh với dữ liệu tham khảo từ eloratings.net.
2. **`notebooks/02_ml_modeling.ipynb`** — tạo đặc trưng, huấn luyện và so sánh 4 mô hình,
   lưu mô hình tốt nhất (XGBoost) vào `models/`.
3. **`notebooks/03_monte_carlo.ipynb`** — mô phỏng vòng knockout World Cup 2026, xuất
   xác suất vô địch ra `output/predictions_wc2026.csv`.

Hoặc chạy trực tiếp các module trong `src/` để kiểm tra nhanh (không cần mở notebook):

```bash
python -m src.elo_engine            # Chạy Elo qua toàn bộ lịch sử, in top 10
python -m src.data_preprocessing    # Tạo final_features.csv
python -m src.simulator             # Self-test Monte Carlo với dữ liệu giả
python -m tests.test_elo_and_features   # Chạy toàn bộ 23 unit test
```

## Dữ liệu

- **`results.csv`, `shootouts.csv`, `former_names.csv`, `goalscorers.csv`** — bộ dữ liệu
  "International football results from 1872 to 2026" (Kaggle).
- **`eloratings_net_scraped.csv`** — dữ liệu Elo tham khảo scrape từ
  [eloratings.net](https://eloratings.net), dùng để đối chiếu và hiệu chỉnh hệ thống Elo
  tự xây dựng.

> **Lưu ý quan trọng:** dữ liệu vòng bảng World Cup 2026 (72 trận) trong `results.csv`
> đã được nhóm chủ động thu thập và xác minh tỷ số thật từ các nguồn báo chí thể thao
> (do dataset Kaggle gốc chỉ có khung lịch đấu, chưa có tỷ số tại thời điểm thu thập).
> Quá trình xác minh đối chiếu chéo với bảng xếp hạng chính thức — chi tiết xem mục 1
> của `notebooks/03_monte_carlo.ipynb`.

## Kết quả chính

| Mô hình | Accuracy | Log-loss |
|---|---|---|
| **XGBoost (đã tune)** | **0,610** | **0,859** |
| Logistic Regression | 0,6090 | 0,8605 |
| Random Forest | 0,6057 | 0,8638 |
| KNN (k=75) | 0,5986 | 0,8808 |
| Baseline (luôn đoán home_win) | 0,4722 | — |


Dự đoán xác suất vô địch World Cup 2026 (top 5, theo mô phỏng 100.000 lượt):
**Argentina (~23%) > Spain (~16%) > France (~14%) > Brazil (~8%) > England (~8%)**

## Công nghệ sử dụng

Python, pandas, numpy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn, Jupyter.