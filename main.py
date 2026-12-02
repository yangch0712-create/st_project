import streamlit as st
import pandas as pd
import numpy as np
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

# =====================================
# 2. 디자인 설정
# =====================================
st.markdown("""
<style>
    .main {
        background-color: #f8faff;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #172554;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #172554;
        margin-bottom: 8px;
    }

    .question-box {
        background: linear-gradient(90deg, #e8f1ff, #f0f5ff);
        padding: 18px 22px;
        border-radius: 12px;
        border: 1px solid #d5e3ff;
        margin-bottom: 20px;
        font-size: 17px;
        color: #1e293b;
    }

    .section-box {
        background-color: white;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #dce5f3;
        margin-bottom: 12px;
    }

    .conclusion-box {
        background: linear-gradient(110deg, #eaf2ff, #f1f0ff);
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #b9d0ff;
        line-height: 1.8;
        font-size: 16px;
    }

    .small-caption {
        color: #64748b;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        background-color: #f5f8ff;
        border: 1px solid #d8e4ff;
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================
# 3. 제목
# =====================================
st.markdown(
    '<div class="main-title">📊 청소년 아침식사 결식률과 신체활동 실천율 회귀분석</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="question-box">
    <b>🔎 탐구 질문</b><br>
    청소년의 아침식사 결식률이 높아질수록 신체활동 실천율은 얼마나 감소하는가?
</div>
""", unsafe_allow_html=True)

# =====================================
# 4. 데이터 입력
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
# 5. 분석 설정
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

data = df[df["성별"] == "전체"].copy()
data = data.sort_values("연도").reset_index(drop=True)

x = data["아침식사 결식률"].to_numpy(dtype=float)
y = data[activity].to_numpy(dtype=float)

# =====================================
# 6. 회귀분석
# =====================================
reg = stats.linregress(x, y)

slope = reg.slope
intercept = reg.intercept
r = reg.rvalue
p = reg.pvalue

pred = intercept + slope * x
residual = y - pred

sse = np.sum(residual ** 2)
sst = np.sum((y - np.mean(y)) ** 2)

r2 = 1 - (sse / sst) if sst != 0 else 0

mse = np.mean(residual ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(residual))

# 평균값 베이스라인
baseline_pred = np.full(len(y), np.mean(y))

baseline_mse = np.mean((y - baseline_pred) ** 2)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae = np.mean(np.abs(y - baseline_pred))

data["회귀 예측값"] = pred
data["잔차"] = residual

# =====================================
# 7. 연도별 변화 그래프
# =====================================
st.markdown("### 📈 0. 연도별 아침식사 결식률 및 신체활동 실천율")

fig_combined = make_subplots(
    specs=[[{"secondary_y": True}]]
)

# 아침식사 결식률
fig_combined.add_trace(
    go.Scatter(
        x=data["연도"],
        y=data["아침식사 결식률"],
        mode="lines+markers+text",
        text=data["아침식사 결식률"].astype(str) + "%",
        textposition="top center",
        name="아침식사 결식률",
        line=dict(color="#F97316", width=3),
        marker=dict(size=9)
    ),
    secondary_y=False
)

# 신체활동 실천율
fig_combined.add_trace(
    go.Scatter(
        x=data["연도"],
        y=data[activity],
        mode="lines+markers+text",
        text=data[activity].astype(str) + "%",
        textposition="bottom center",
        name=activity,
        line=dict(color="#3B82F6", width=3),
        marker=dict(size=9, symbol="diamond")
    ),
    secondary_y=True
)

fig_combined.update_layout(
    height=420,
    template="plotly_white",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        y=1.12,
        x=0
    ),
    margin=dict(l=20, r=20, t=50, b=20)
)

fig_combined.update_xaxes(
    title_text="연도",
    dtick=1
)

fig_combined.update_yaxes(
    title_text="아침식사 결식률 (%)",
    title_font=dict(color="#F97316"),
    tickfont=dict(color="#F97316"),
    range=[min(x) - 3, max(x) + 4],
    secondary_y=False
)

fig_combined.update_yaxes(
    title_text="신체활동 실천율 (%)",
    title_font=dict(color="#3B82F6"),
    tickfont=dict(color="#3B82F6"),
    range=[max(0, min(y) - 5), max(y) + 8],
    secondary_y=True
)

st.plotly_chart(
    fig_combined,
    use_container_width=True
)

st.divider()

# =====================================
# 8. 회귀모형 평가 지표
# =====================================
st.markdown("### 📌 1. 회귀모형 평가 지표")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "결정계수 (R²)",
    f"{r2:.4f}"
)

c2.metric(
    "MSE",
    f"{mse:.4f}"
)

c3.metric(
    "MAE",
    f"{mae:.4f}"
)

c4.metric(
    "회귀계수 (기울기)",
    f"{slope:.4f}"
)

# 회귀식
st.markdown("#### 📐 도출된 회귀식")

st.latex(
    rf"\hat{{Y}} = {intercept:.4f} {slope:+.4f}X"
)

st.caption(
    "X: 아침식사 결식률(%) / Y: 선택한 신체활동 실천율(%)"
)

st.divider()

# =====================================
# 9. 실제 데이터와 회귀선
# =====================================
st.markdown("### 📉 2. 실제 데이터와 회귀선")

col1, col2 = st.columns([1.15, 0.85])

with col1:
    fig_reg = go.Figure()

    fig_reg.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=data["연도"].astype(str),
            textposition="top center",
            name="실제 관측값",
            marker=dict(
                size=12,
                color="#3B82F6"
            )
        )
    )

    x_line = np.linspace(min(x), max(x), 100)
    y_line = intercept + slope * x_line

    fig_reg.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name="회귀선",
            line=dict(
                color="#10B981",
                width=3
            )
        )
    )

    fig_reg.update_layout(
        height=400,
        template="plotly_white",
        xaxis_title="아침식사 결식률 (%)",
        yaxis_title="신체활동 실천율 (%)",
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(
        fig_reg,
        use_container_width=True
    )

with col2:
    st.markdown("#### 🔍 분석 결과 해석")

    if slope < 0:
        st.info(
            f"아침식사 결식률이 1%p 증가할 때 "
            f"{activity}은 평균적으로 약 "
            f"{abs(slope):.3f}%p 감소하는 경향을 보입니다."
        )
    elif slope > 0:
        st.info(
            f"아침식사 결식률이 1%p 증가할 때 "
            f"{activity}은 평균적으로 약 "
            f"{slope:.3f}%p 증가하는 경향을 보입니다."
        )
    else:
        st.info(
            "두 변수 사이에서 뚜렷한 선형 관계가 나타나지 않았습니다."
        )

    st.markdown("#### 📊 결정계수 해석")

    st.write(
        f"결정계수는 **{r2:.4f}**입니다."
    )

    st.write(
        f"이번 회귀모형은 선택한 신체활동 지표의 변동 중 "
        f"약 **{r2 * 100:.2f}%**를 설명합니다."
    )

    st.markdown("#### 📌 p-value")

    st.write(f"p-value: **{p:.5f}**")

    if p < 0.05:
        st.success(
            "p-value가 0.05보다 작아 통계적으로 유의한 선형 관계가 관찰되었습니다."
        )
    else:
        st.warning(
            "p-value가 0.05보다 커 통계적으로 유의한 선형 관계가 확인되었다고 보기 어렵습니다."
        )

st.divider()

# =====================================
# 10. 회귀모형 비교
# =====================================
st.markdown("### ⚖️ 3. 회귀모형 비교")

comparison = pd.DataFrame({
    "모델": [
        "평균값 베이스라인",
        "단순 선형회귀모형"
    ],
    "결정계수 (R²)": [
        0.0000,
        r2
    ],
    "MSE": [
        baseline_mse,
        mse
    ],
    "MAE": [
        baseline_mae,
        mae
    ],
    "RMSE": [
        baseline_rmse,
        rmse
    ]
})

st.dataframe(
    comparison.round(4),
    use_container_width=True,
    hide_index=True
)

chart1, chart2 = st.columns(2)

with chart1:
    fig_mse = go.Figure()

    fig_mse.add_trace(
        go.Bar(
            x=comparison["모델"],
            y=comparison["MSE"],
            marker_color=["#A5B4C7", "#10B981"],
            text=comparison["MSE"].round(3),
            textposition="outside"
        )
    )

    fig_mse.update_layout(
        title="MSE (평균제곱오차) 비교",
        height=320,
        template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=20)
    )

    st.plotly_chart(
        fig_mse,
        use_container_width=True
    )

with chart2:
    fig_mae = go.Figure()

    fig_mae.add_trace(
        go.Bar(
            x=comparison["모델"],
            y=comparison["MAE"],
            marker_color=["#A5B4C7", "#6366F1"],
            text=comparison["MAE"].round(3),
            textposition="outside"
        )
    )

    fig_mae.update_layout(
        title="MAE (평균절대오차) 비교",
        height=320,
        template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=20)
    )

    st.plotly_chart(
        fig_mae,
        use_container_width=True
    )

if mse < baseline_mse and mae < baseline_mae:
    st.success(
        "이번 데이터에서는 단순 선형회귀모형의 MSE와 MAE가 "
        "평균값 베이스라인보다 모두 낮았습니다."
    )
else:
    st.warning(
        "이번 데이터에서는 단순 선형회귀모형이 "
        "평균값 베이스라인보다 모든 오차 지표에서 우수하지는 않았습니다."
    )

st.divider()

# =====================================
# 11. 연도별 예측값 및 잔차
# =====================================
st.markdown("### 🔎 4. 연도별 예측값 및 잔차")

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

fig_residual = go.Figure()

fig_residual.add_trace(
    go.Bar(
        x=data["연도"],
        y=data["잔차"],
        marker_color="#F97316",
        name="잔차"
    )
)

fig_residual.add_hline(
    y=0,
    line_dash="dash",
    line_color="#334155"
)

fig_residual.update_layout(
    title="연도별 잔차 분석",
    xaxis_title="연도",
    yaxis_title="잔차(%p)",
    height=320,
    template="plotly_white"
)

st.plotly_chart(
    fig_residual,
    use_container_width=True
)

st.divider()

# =====================================
# 12. 최종 발표 결론
# =====================================
st.markdown("### 🏆 5. 최종 발표 결론")

if slope < 0:
    relationship = (
        f"아침식사 결식률이 1%p 증가할 때 "
        f"{activity}은 약 {abs(slope):.3f}%p 감소하는 경향을 보였다."
    )
    direction = "감소하는"
    relation_name = "음의 선형 관계"
elif slope > 0:
    relationship = (
        f"아침식사 결식률이 1%p 증가할 때 "
        f"{activity}은 약 {slope:.3f}%p 증가하는 경향을 보였다."
    )
    direction = "증가하는"
    relation_name = "양의 선형 관계"
else:
    relationship = "두 변수 사이에서 뚜렷한 선형 관계가 나타나지 않았다."
    direction = "뚜렷한 방향으로 변화한다고 보기 어려운"
    relation_name = "뚜렷한 선형 관계가 없는"

if p < 0.05:
    significance_comment = (
        "p-value가 0.05보다 작아 통계적으로 유의한 선형 관계가 관찰되었다."
    )
else:
    significance_comment = (
        "p-value가 0.05보다 커 통계적으로 유의한 관계가 확인되었다고 보기 어렵다."
    )

if mse < baseline_mse and mae < baseline_mae:
    model_comment = (
        "단순 선형회귀모형은 평균값 베이스라인보다 "
        "MSE와 MAE가 모두 낮아 이번 자료에서 더 작은 예측 오차를 보였다."
    )
else:
    model_comment = (
        "단순 선형회귀모형이 평균값 베이스라인보다 "
        "모든 예측 오차를 낮추지는 못했다."
    )

automatic_conclusion = f"""
이번 탐구에서는 2019년부터 2025년까지의 전체 청소년 자료를 활용하여
아침식사 결식률과 {activity} 사이의 관계를 단순 선형회귀분석으로 살펴보았다.

분석 결과, {relationship}

회귀모형의 결정계수(R²)는 {r2:.4f}로 나타났으며,
선택한 신체활동 지표의 변동 중 약 {r2 * 100:.2f}%를 설명하였다.

{significance_comment}

또한 {model_comment}

이번 탐구를 통해 청소년의 식습관과 신체활동 실천율 사이의 관계를
실제 통계자료와 그래프를 이용해 확인할 수 있었다.

다만 분석에 사용한 자료는 7개 연도에 한정되어 있고,
수면 시간이나 학업 스트레스 등 다른 요인을 통제하지 못했다.
따라서 두 변수 사이의 관계만으로 아침식사 결식이 신체활동 감소의
직접적인 원인이라고 단정할 수는 없다.

앞으로는 더 긴 기간의 자료와 다양한 생활습관 변수를 함께 분석하여
두 변수 사이의 관계를 더욱 구체적으로 살펴볼 필요가 있다.
"""

st.markdown(
    f"""
    <div class="conclusion-box">
        <h3>💡 핵심 요약</h3>
        아침식사 결식률이 높아질수록 신체활동 실천율이
        {direction} 경향을 확인하였다.
        <br><br>
        <b>결정계수(R²): {r2:.4f}</b>
        <br>
        <b>회귀계수: {slope:.4f}</b>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("#### 📝 최종 결론")

final_conclusion = st.text_area(
    "자동 생성된 결론을 확인하고 필요한 내용을 수정하세요.",
    value=automatic_conclusion,
    height=260
)

st.download_button(
    label="📥 최종 발표 결론 다운로드",
    data=final_conclusion,
    file_name="청소년_생활습관_회귀분석_최종결론.txt",
    mime="text/plain",
    use_container_width=True
)

st.divider()

# =====================================
# 13. 분석의 한계 및 개선 방향
# =====================================
st.markdown("### ⚠️ 6. 분석의 한계 및 개선 방향")

with st.expander("분석의 한계 자세히 보기", expanded=False):

    st.markdown("""
    **1. 데이터 개수의 한계**

    2019년부터 2025년까지 총 7개 연도의 자료만 사용했기 때문에
    결과를 모든 청소년에게 일반화하기 어렵다.

    **2. 인과관계의 한계**

    회귀분석은 두 변수 사이의 관계를 설명하는 방법이며,
    아침식사 결식이 신체활동 감소의 직접적인 원인이라는 사실을
    증명하지는 못한다.

    **3. 외부 요인의 영향**

    수면 시간, 학업 스트레스, 개인의 건강 상태 등
    다른 요인을 분석에 포함하지 못했다.

    **4. 시간적 추세의 영향**

    두 지표가 연도에 따라 서로 반대 방향으로 변화했기 때문에
    이러한 시간적 변화가 회귀분석 결과에 영향을 미쳤을 가능성이 있다.

    **5. 예측력 검증의 부족**

    동일한 7개 연도 자료로 회귀모형을 만들고 평가했으므로
    새로운 자료에서도 같은 예측 성능을 보일지는 확인하지 못했다.

    ---

    **개선 방향**

    - 더 긴 기간의 통계자료 확보
    - 수면 시간과 학업 스트레스 등 추가 변수 분석
    - 개인별 자료를 활용한 분석
    - 새로운 자료를 이용한 예측 성능 검증
    """)

# =====================================
# 14. 자료 출처
# =====================================
st.divider()

st.caption(
    "자료: 제공된 청소년건강행태조사 수치 | "
    "분석 기간: 2019~2025년 | "
    "분석 방법: 단순 선형회귀분석"
)
