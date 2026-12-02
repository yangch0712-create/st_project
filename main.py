import streamlit as st
import pandas as pd
import numpy as np
import base64
from html import escape
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
# 3. 사이드바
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
# 4. 데이터 필터링
# =====================================
data = df[df["성별"] == "전체"].copy()
data = data.sort_values("연도").reset_index(drop=True)

x = data["아침식사 결식률"].to_numpy(dtype=float)
y = data[activity].to_numpy(dtype=float)

# =====================================
# 5. 연도별 통합 꺾은선 그래프
# =====================================
st.subheader("📉 0. 연도별 아침식사 결식률 및 신체활동 실천율 추이 비교")

fig_combined = make_subplots(
    specs=[[{"secondary_y": True}]]
)

fig_combined.add_trace(
    go.Scatter(
        mode="lines",
        name="회귀선",
        line=dict(color="#00CC96", width=3)
    )
)

fig.update_layout(
    height=480,
    xaxis_title="아침식사 결식률 (%)",
    yaxis_title=f"{activity} (%)",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# =====================================
# 9. 회귀모형 비교
# =====================================
st.divider()
st.subheader("📊 3. 회귀모형 비교")

comparison = pd.DataFrame({
    "모델": ["평균값 베이스라인", "단순 선형회귀모형"],
    "결정계수 (R²)": [0.0000, r2],
    "MSE": [baseline_mse, mse],
    "MAE": [baseline_mae, mae],
    "RMSE": [baseline_rmse, rmse]
})

st.dataframe(
    comparison.round(4),
    use_container_width=True,
    hide_index=True
)

col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    fig2_mse = go.Figure()

    fig2_mse.add_trace(
        go.Bar(
            x=comparison["모델"],
            y=comparison["MSE"],
            marker_color=["#A0A0A0", "#00CC96"],
            text=comparison["MSE"].round(3),
            textposition="outside"
        )
    )

    fig2_mse.update_layout(
        title="MSE (평균제곱오차) 비교",
        yaxis_title="MSE",
        height=380,
        template="plotly_white"
    )

    st.plotly_chart(fig2_mse, use_container_width=True)

with col_chart2:
    fig2_mae = go.Figure()

    fig2_mae.add_trace(
        go.Bar(
            x=comparison["모델"],
            y=comparison["MAE"],
            marker_color=["#A0A0A0", "#636EFA"],
            text=comparison["MAE"].round(3),
            textposition="outside"
        )
    )

    fig2_mae.update_layout(
        title="MAE (평균절대오차) 비교",
        yaxis_title="MAE",
        height=380,
        template="plotly_white"
    )

    st.plotly_chart(fig2_mae, use_container_width=True)

st.caption(
    "※ 두 모델 모두 2019~2025년 7개 연도 데이터 기준"
)

# =====================================
# 10. 연도별 예측값과 잔차
# =====================================
st.divider()
st.subheader("🔍 4. 연도별 예측값 및 잔차")

result_table = data[
    [
        "연도",
        "아침식사 결식률",
        activity,
        "회귀 예측값",
        "잔차"
    ]
].copy()

result_table.columns = [
    "연도",
    "결식률(%)",
    "실제 실천율(%)",
    "예측 실천율(%)",
    "잔차(%p)"
]

st.dataframe(
    result_table.round(3),
    use_container_width=True,
    hide_index=True
)

fig3 = go.Figure()

fig3.add_trace(
    go.Bar(
        x=data["연도"],
        y=data["잔차"],
        marker_color="#EF553B",
        name="잔차"
    )
)

fig3.add_hline(
    y=0,
    line_dash="dash",
    line_color="black"
)

fig3.update_layout(
    title="연도별 잔차 분석",
    xaxis_title="연도",
    yaxis_title="잔차(%p)",
    height=350,
    template="plotly_white"
)

st.plotly_chart(fig3, use_container_width=True)

# =====================================
# 11. 수치 요약
# =====================================
st.divider()
st.subheader("💡 5. 분석 수치 요약")

st.markdown(f"""
- **분석 대상:** 전체 청소년
- **선택 지표:** {activity}
- **회귀계수 (기울기):** {slope:.4f}
- **결정계수 (R²):** {r2:.4f}
- **MSE:** {mse:.4f}
- **MAE:** {mae:.4f}
- **RMSE:** {rmse:.4f}
- **p-value:** {p:.5f}
""")

# =====================================
# 12. 분석의 한계
# =====================================
st.divider()
st.subheader("⚠️ 6. 분석의 한계 및 개선 방향")

with st.expander("분석의 한계 자세히 보기", expanded=True):
    st.markdown("""
    1. **데이터 개수의 한계:** 2019~2025년 7개 연도만 분석했습니다.
    2. **인과관계의 한계:** 회귀분석은 관계를 설명하지만 원인과 결과를 증명하지 않습니다.
    3. **외부 요인의 영향:** 수면 시간, 학업 스트레스, 코로나19 등의 변수를 통제하지 못했습니다.
    4. **시간적 추세:** 두 지표가 연도별로 반대 방향으로 변화한 것이 결과에 영향을 미쳤을 수 있습니다.
    5. **예측력 검증 부족:** 동일한 데이터로 모델을 학습하고 평가했습니다.

    **개선 방향**
    - 더 긴 기간의 데이터 확보 및 개인별 설문자료 활용
    - 수면 시간과 학업 스트레스 등 추가 변수 분석
    - 새로운 데이터로 예측 성능 검증
    """)

# =====================================
# 13. 직접 작성하는 결론
# =====================================
st.divider()
st.subheader("🎓 7. 최종 발표 결론 직접 작성")

conclusion_text = st.text_area(
