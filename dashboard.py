import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# 1. Cấu hình trang & Từ điển ánh xạ Tiếng Việt
st.set_page_config(page_title="Air Guard - Hệ thống Cảnh báo AQI", layout="wide")

# Ánh xạ từ nhãn gốc sang tiếng Việt
AQI_VI_MAP = {
    "Good": "Tốt",
    "Moderate": "Trung bình",
    "Unhealthy_for_Sensitive_Groups": "Kém",
    "Unhealthy": "Xấu",
    "Very_Unhealthy": "Rất xấu",
    "Hazardous": "Nguy hại"
}

# Bảng màu chuẩn theo nhãn tiếng Việt
AQI_COLORS_VI = {
    "Tốt": "#00e400",
    "Trung bình": "#ffff00",
    "Kém": "#ff7e00",
    "Xấu": "#ff0000",
    "Rất xấu": "#8f3f97",
    "Nguy hại": "#7e0023"
}

AQI_ORDER_VI = ["Tốt", "Trung bình", "Kém", "Xấu", "Rất xấu", "Nguy hại"]

PROJECT_ROOT = Path(__file__).parent
SELF_ALERTS_PATH = PROJECT_ROOT / "data/processed/alerts_self_training_sample.csv"
CO_ALERTS_PATH = PROJECT_ROOT / "data/processed/alerts_co_training_sample.csv"

@st.cache_data
def load_data(path):
    if not path.exists(): return None
    df = pd.read_csv(path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    # Chuyển đổi nhãn dự báo sang tiếng Việt ngay khi tải dữ liệu
    df['y_pred_vi'] = df['y_pred'].map(AQI_VI_MAP)
    return df

# 2. Sidebar điều khiển
st.sidebar.header("🕹️ Dasboard")
method = st.sidebar.radio("Phương pháp học máy:", ["Self-Training", "Co-Training"])
data_path = SELF_ALERTS_PATH if method == "Self-Training" else CO_ALERTS_PATH
df = load_data(data_path)

if df is not None:
    station = st.sidebar.selectbox("Chọn trạm quan trắc:", sorted(df['station'].unique()))
    station_df = df[df['station'] == station].sort_values('datetime')

    # 3. Tiêu đề và Chỉ số chính
    st.title(f"🌍 Hệ thống Giám sát Không khí - Trạm {station}")
    
    col1, col2, col3 = st.columns(3)
    latest = station_df.iloc[-1]
    alerts_count = int(station_df['is_alert'].sum())
    
    col1.metric("Mức độ hiện tại", latest['y_pred_vi'])
    col2.metric("Số cảnh báo đỏ 🚨", alerts_count)
    col3.metric("Mô hình đang dùng", method)

    # 4. Biểu đồ tương tác
    st.subheader("📊 Diễn biến Chất lượng không khí (AQI Class)")
    
    fig = px.scatter(
        station_df, 
        x='datetime', 
        y='y_pred_vi', 
        color='y_pred_vi',
        color_discrete_map=AQI_COLORS_VI, 
        category_orders={"y_pred_vi": AQI_ORDER_VI},
        labels={"y_pred_vi": "Chất lượng không khí", "datetime": "Thời gian"},
        title=f"Lịch sử chất lượng không khí tại trạm {station}"
    )

    # Thêm đường kẻ mờ nối các điểm để dễ theo dõi xu hướng
    # Lưu ý: y vẫn dùng y_pred_vi để khớp với trục tung
    fig.add_trace(px.line(station_df, x='datetime', y='y_pred_vi').data[0])
    fig.data[-1].line.color = 'rgba(100, 100, 100, 0.3)' 
    fig.data[-1].showlegend = False

    st.plotly_chart(fig, use_container_width=True)

    # 5. Khu vực cảnh báo khẩn cấp
    if alerts_count > 0:
        st.warning(f"Phát hiện {alerts_count} thời điểm ô nhiễm vượt ngưỡng an toàn!")
        with st.expander("Xem chi tiết các mốc thời gian cảnh báo"):
            alert_only = station_df[station_df['is_alert'] == 1]
            # Hiển thị bảng với nhãn Tiếng Việt cho giảng viên dễ đọc
            st.dataframe(alert_only[['datetime', 'y_pred_vi']].tail(20), use_container_width=True)
    else:
        st.success("Chỉ số không khí tại trạm này đang ở mức an toàn.")

else:
    st.error("⚠️ Không tìm thấy dữ liệu. Vui lòng kiểm tra thư mục data/processed/.")