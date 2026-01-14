# 🌬️ Mini Project AIR GUARD: Dự Báo PM2.5 và Cảnh Báo AQI theo Trạm

Dự án này là một hệ thống "end-to-end pipeline" được xây dựng trên bộ dữ liệu **Beijing Multi-Site Air Quality** (12 trạm). Mục tiêu chính là giải quyết thách thức khan hiếm nhãn AQI chuẩn bằng cách áp dụng các kỹ thuật **Học bán giám sát (Semi-supervised Learning)**.

**Môn học:** Khai phá dữ liệu (Data Mining)  
**Nhóm:** 8  
**Giảng viên:** ThS. Lê Thị Thùy Trang / ThS. Nguyễn Duy Khương

---

## 👥 Thành viên Nhóm

| STT | Họ và Tên | Mã Sinh Viên | Vai trò |
|---|---|---|---|
| 1 | Vũ Ngọc Bảo | 1771020079 | Trưởng nhóm, Code chính |
| 2 | Nguyễn Đức Mạnh | 1771020456 | Phân tích EDA, Viết báo cáo |
| 3 | Hoàng Minh Chí | 1771020096 | Chạy mô hình |
| 4 | Trần Tiến Quang | 1771020569 | Viết báo cáo |

---

## 📌 1. Mục tiêu dự án
* **Dự báo PM2.5**: Sử dụng hồi quy và ARIMA.
* **Phân lớp AQI**: Phân loại mức độ ô nhiễm để đưa ra cảnh báo theo từng trạm.
* **Học bán giám sát**: Cải thiện mô hình bằng thuật toán **Self-Training** và **Co-Training** khi dữ liệu bị thiếu nhãn hoặc nhãn không chuẩn.
* **Đánh giá & So sánh**: So sánh hiệu năng giữa mô hình giám sát truyền thống (Baseline) và các phương pháp bán giám sát.

---

## 🛠️ 2. Cài đặt môi trường
Dự án được triển khai trên môi trường ảo Conda với Python 3.11.

```bash
# Tạo môi trường ảo
conda create -n beijing_env python=3.11 -y
conda activate beijing_env

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# Đăng ký kernel cho Jupyter Notebook
python -m ipykernel install --user --name beijing_env --display-name "beijing_env"
```

---

## 🚀 3. Pipeline thực hiện (Notebook-per-task)
Quy trình được chia nhỏ thành từng nhiệm vụ cụ thể để dễ quản lý và theo dõi:

| STT | Notebook | Mục tiêu |
|---:|---|---|
| 01 | `preprocessing_and_eda.ipynb`| Làm sạch dữ liệu, tạo đặc trưng thời gian cơ bản. |
| 02 | `semi_dataset_preparation.ipynb`| Giả lập thiếu nhãn (`LABEL_MISSING_FRACTION`) trong tập huấn luyện. |
| 03 | `feature_preparation.ipynb`| Xây dựng tập đặc trưng hoàn chỉnh cho phân lớp. |
| 04 | `classification_modelling.ipynb`| Huấn luyện mô hình **Supervised Baseline**. |
| 05 | `semi_self_training.ipynb`| Thực hiện vòng lặp **Self-Training** với ngưỡng $\tau$. |
| 06 | `semi_co_training.ipynb`| Thực hiện **Co-Training** với 2 góc nhìn đặc trưng (Views). |
| 07 | `semi_supervised_report.ipynb`| Tổng hợp báo cáo, so sánh Accuracy, F1-macro và cảnh báo trạm. |

---

## 🔬 4. Phương pháp Học bán giám sát

### Self-Training (Tự huấn luyện)
Sử dụng mô hình ban đầu được huấn luyện trên tập nhỏ có nhãn để dự đoán cho dữ liệu chưa có nhãn. Các mẫu có độ tin cậy $P \ge \tau$ (mặc định $\tau = 0.9$) sẽ được gán nhãn giả (pseudo-labels) và bổ sung vào tập huấn luyện.

### Co-Training (Đồng huấn luyện)
Sử dụng hai mô hình huấn luyện song song trên hai nhóm đặc trưng độc lập (View 1: Thời gian; View 2: Môi trường/Khí tượng). Hai mô hình trao đổi những mẫu mà chúng tự tin nhất để hỗ trợ lẫn nhau.

---

## 📁 5. Cấu trúc thư mục

```
air_guard/
├─ data/
│  ├─ raw/           # File ZIP dữ liệu gốc PRSA2017
│  └─ processed/      # File parquet, metrics và các bản ghi cảnh báo
├─ notebooks/        # Các file Jupyter Notebook theo pipeline
├─ src/              # Thư viện mã nguồn xử lý (OOP)
├─ run_papermill.py  # Script chạy toàn bộ pipeline tự động
├─ requirements.txt  # Danh sách thư viện cần thiết
└─ README.md         # Tài liệu dự án
```

---

## 📈 6. Cách chạy dự án

```bash
python run_papermill.py
```

Kết quả báo cáo sẽ được sinh ra tại thư mục `notebooks/runs/`.

---

## 7) MINI PROJECT: Semi‑Supervised AQI + Alerts theo trạm

### 7.1 Mục tiêu
Xây dựng hệ thống:
- dự đoán `aqi_class` cho từng timestamp/trạm
- sinh **cảnh báo** theo trạm (`is_alert`)
- khi **thiếu nhãn AQI** (hoặc nhãn không chuẩn), dùng **Self‑Training** và **Co‑Training** để cải thiện chất lượng.

### 7.2 Thiết kế thí nghiệm (bắt buộc)
1) **Baseline supervised**  
   - Chạy `classification_modelling.ipynb`  
   - Lấy `accuracy`, `f1_macro` từ `data/processed/metrics.json`

2) **Giả lập thiếu nhãn (train‑only)**  
   - Chạy `semi_dataset_preparation.ipynb` với:
     - `LABEL_MISSING_FRACTION ∈ {0.7, 0.9, 0.95, 0.98}`

3) **Self‑Training**  
   - Chạy `semi_self_training.ipynb` với:
     - `TAU ∈ {0.8, 0.9, 0.95}`
   - Phân tích: vòng lặp nào bắt đầu “bão hoà”, số pseudo‑labels tăng/giảm ra sao.

4) **Co‑Training**  
   - Chạy `semi_co_training.ipynb` với `TAU` giống Self‑Training
   - Bắt buộc thử 2 chế độ:
     - **Auto split views** (để `VIEW1_COLS=None`, `VIEW2_COLS=None`)
     - **Manual views**: tự thiết kế 2 views và giải thích vì sao hợp lý.

---

## 8) Author
Project được thực hiện bởi:
**Trang Le**

## 9) License
MIT — sử dụng tự do cho nghiên cứu, học thuật và ứng dụng nội bộ.
