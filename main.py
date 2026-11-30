import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats

# =====================================
# 1. 페이지 설정
# =====================================
st.set_page_config(
    page_title="청소년 생활습관 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 청소년 아침식사 결식률과 신체활동 실천율 회귀분석")

st.markdown("""
**탐구 질문:** 청소년의 아침식사 결식률이 높아질수록 
신체활동 실천율은 얼마나 감소하는가?

**분석 대상:** 전체 청소년 (2019~2025년)  
**분석 방법:** 단순 선형회귀분석
""")

st.divider()

# =====================================
# 2. 데이터 입력
# =====================================
@st.cache_data
def load_data():
    records = [
        ("전체", 2019, 35.7, 29.8, 56.4, 28.9),
        ("전체", 2020, 37.3, 19.1, 39.6, 25.6),
        ("전체", 2021, 38.0, 18.2, 39.1, 26.4),
        ("전체", 2022, 39.0, 21.9, 45.0, 27.6),
        ("전체", 2023, 41.1, 14.6, 34.3, 23.9),
        ("전체", 2024, 42.4, 13.5, 33.0, 21.9),
        ("전체", 2025, 43.6, 11.4, 28.9, 21.9),
    ]

    columns = [
        "성별",
        "연도",
        "아침식사 결식률",
        "하루 60분 주5일 이상 신체활동 실천율",
        "주3일 이상 고강도 신체활동 실천율",
        "주3일 이상 근력강화운동 실천율"
    ]

    return pd.DataFrame(records, columns=columns)


df = load_data()

# =====================================
# 3. 사이드바 (지표만 선택)
# =====================================
st.sidebar.header("🎛️ 분석 설정")

activity_options = [
    "하루 60분 주5일 이상 신체활동 실천율",
    "주3일 이상 고강도 신체활동 실천율",
    "주3일 이상 근력강화운동 실천율"
]

activity = st.sidebar.selectbox(
    "신체활동 지표 선택",
    activity_options
)

# =====================================
# 4. 데이터 필터링 ('전체' 고정)
# =====================================
data = df[df["성별"] == "전체"].copy()
data = data.sort_values("연도").reset_index(drop=True)

x = data["아침식사 결식률"].to_numpy(dtype=float)
y = data[activity].to_numpy(dtype=float)

# =====================================
# 5. 최상단 꺾은선 그래프 2개 (연도별 추이 비교)
# =====================================
st.subheader("📉 0. 연도별 아침식사 결식률 및 신체활동 실천율 추이")

col_line1, col_line2 = st.columns(2)

with col_line1:
    fig_line1 = go.Figure()
    fig_line1.add_trace(
        go.Scatter(
            x=data["연도"],
            y=data["아침식사 결식률"],
            mode="lines+markers+text",
            text=data["아침식사 결식률"].astype(str) + "%",
            textposition="top center",
            name="아침식사 결식률",
            line=dict(color="#EF553B", width=3),
            marker=dict(size=9)
        )
    )
    fig_line1.update_layout(
        title="연도별 아침식사 결식률 변화 (%)",
        xaxis_title="연도",
        yaxis_title="결식률 (%)",
        yaxis_range=[min(x) - 3, max(x) + 4],
        height=380,
        template="plotly_white
