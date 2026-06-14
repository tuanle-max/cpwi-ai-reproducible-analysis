# cpwi-ai-reproducible-analysis

## Mục đích của dự án
Dự án này thực hiện phân tích chuỗi thời gian đối với giá ALGO/USD lịch sử, sử dụng mô hình học sâu LSTM để dự báo, đồng thời mô phỏng dữ liệu giao dịch trên mạng Algorand để thực hiện bài toán phát hiện bất thường bằng thuật toán không giám sát Isolation Forest. Mục tiêu chính là cung cấp một luồng phân tích khoa học hoàn chỉnh, có khả năng tái tạo (reproducible), và hoàn toàn không sử dụng dữ liệu ảo cho các kết quả (tất cả được tính toán dựa trên dữ liệu thật hoặc mô phỏng có căn cứ từ MainNet).

## Cách cài đặt và chạy

1. Clone repository này về máy.
2. Cài đặt các thư viện phụ thuộc:
```bash
pip install -r requirements.txt
```
3. Chạy luồng phân tích end-to-end:
```bash
python src/run_analysis.py
```
*Lưu ý: Dữ liệu giá ALGO/USD gốc được cung cấp ở `data/raw/algo-usd.csv`. Script sẽ tự động đọc dữ liệu này, tiền xử lý, huấn luyện LSTM, mô phỏng dữ liệu giao dịch và chạy Isolation Forest.*

## Các kết quả chính
- **Mô hình LSTM:** Dự báo giá ALGO 1 bước (1-step) và 30 ngày (walk-forward) trên tập test.
- **Phát hiện bất thường:** Đánh giá bằng Isolation Forest trên tập giao dịch mô phỏng (dựa trên các thông số như `inter_arrival_ms`, `batch_size`, và `time_to_finality_sec` của Algorand).

### Biểu đồ
Tất cả biểu đồ sinh ra được lưu trong thư mục `outputs/`:
- [ALGO/USD Historical Price](outputs/algo_historical.png)
- [LSTM 30-Day Forecast](outputs/lstm_forecast.png)
- [Isolation Forest Confusion Matrix](outputs/confusion_matrix.png)
- [Anomaly Scores Distribution](outputs/anomaly_scores.png)

## Hướng dẫn reviewer
Để kiểm tra tính tái tạo (reproducibility) của dự án:
1. Đảm bảo môi trường sử dụng các thư viện theo `requirements.txt`.
2. Chạy `python src/run_analysis.py`.
3. Kiểm tra các metrics sinh ra trong file `outputs/metrics.txt`. Do `random_seed=42` được đặt cho toàn bộ các thư viện (Numpy, TensorFlow, Scikit-learn), kết quả dự báo và các metric (MAPE, Precision, Recall, F1-score) luôn giống hệt sau mỗi lần chạy.
