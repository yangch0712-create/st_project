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
# 5. 최상단 통합 꺾은선 그래프 (이중 Y축)
# =====================================
st.subheader("📉 0. 연도별 아침식사 결식률 및 신체활동 실천율 추이 비교")

fig_combined = make_subplots(specs=[[{"secondary_y": True}]])

# 첫 번째 선: 아침식사 결식률 (왼쪽 Y축)
fig_combined.add_trace(
    go.Scatter(
        x=data["연도"],
        y=data["아침식사 결식률"],
        mode="lines+markers+text",
        text=data["아침식사 결식률"].astype(str) + "%",
        textposition="top left",
        name="아침식사 결식률 (좌측 축)",
        line=dict(color="#EF553B", width=3),
        marker=dict(size=10)
    ),
    secondary_y=False
)

# 두 번째 선: 선택한 신체활동 실천율 (오른쪽 Y축)
fig_combined.add_trace(
    go.Scatter(
        x=data["연도"],
        y=data[activity],
        mode="lines+markers+text",
        text=data[activity].astype(str) + "%",
        textposition="bottom right",
        name=f"{activity} (우측 축)",
        line=dict(color="#636EFA", width=3),
        marker=dict(size=10, symbol="diamond")
    ),
    secondary_y=True
)

fig_combined.update_layout(
    title=f"연도별 아침식사 결식률 vs {activity} 변화 추이",
    xaxis_title="연도",
    height=450,
    template="plotly_white",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)

# 왼쪽 Y축 설정 (결식률)
fig_combined.update_yaxes(
    title_text="아침식사 결식률 (%)",
    title_font=dict(color="#EF553B"),
    tickfont=dict(color="#EF553B"),
    range=[min(x) - 3, max(x) + 4],
    secondary_y=False
)

# 오른쪽 Y축 설정 (실천율)
fig_combined.update_yaxes(
    title_text=f"{activity} (%)",
    title_font=dict(color="#636EFA"),
    tickfont=dict(color="#636EFA"),
    range=[max(0, min(y) - 5), max(y) + 8],
    showgrid=False,
    secondary_y=True
)

st.plotly_chart(fig_combined, use_container_width=True)

st.divider()

# =====================================
# 6. 회귀분석 및 오차 계산
# =====================================
reg = stats.linregress(x, y)

slope = reg.slope
intercept = reg.intercept
r = reg.rvalue
p = reg.pvalue

pred = intercept + slope * x
residual = y - pred

# 결정계수
sse = np.sum(residual ** 2)
sst = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - sse / sst

# 오차 평가 지표
mse = np.mean(residual ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(residual))

# 베이스라인 (평균값 예측)
baseline_pred = np.full(len(y), np.mean(y))
baseline_mse = np.mean((y - baseline_pred) ** 2)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae = np.mean(np.abs(y - baseline_pred))

# 예측값 및 잔차 저장
data["회귀 예측값"] = pred
data["잔차"] = residual

# =====================================
# 7. 모델 평가 지표 (MAE, MSE, 결정계수 중심)
# =====================================
st.subheader("📌 1. 회귀모형 평가 지표")

c1, c2, c3, c4 = st.columns(4)

c1.metric("결정계수 (R²)", f"{r2:.4f}")
c2.metric("MSE (평균제곱오차)", f"{mse:.4f}")
c3.metric("MAE (평균절대오차)", f"{mae:.4f}")
c4.metric("회귀계수 (기울기)", f"{slope:.4f}")

st.markdown("### 📐 도출된 회귀식")
st.latex(rf"\hat{{Y}} = {intercept:.4f} {slope:+.4f}X")

# =====================================
# 8. 실제값과 회귀선
# =====================================
st.divider()
st.subheader("📈 2. 실제 데이터와 회귀선")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=x,
        y=y,
        mode="markers+text",
        text=data["연도"].astype(str),
        textposition="top center",
        name="실제 관측값",
        marker=dict(size=12, color="#636EFA")
    )
)

x_line = np.linspace(min(x), max(x), 100)
y_line = intercept + slope * x_line

fig.add_trace(
    go.Scatter(
        x=x_line,
        y=y_line,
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
# 9. 회귀모형 비교 (베이스라인 vs 선형회귀모형)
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
    "※ 위 지표들을 바탕으로 어떤 모델을 채택할지 직접 비교·판단할 수 있습니다. "
    "(두 모델 모두 2019~2025년 7개 연도 데이터 기준)"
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
# 11. 수치 요약 (해석 참고용 데이터)
# =====================================
st.divider()
st.subheader("💡 5. 분석 수치 요약")

st.markdown(f"""
- **분석 대상:** 전체 청소년
- **선택 지표:** {activity}
- **회귀계수 (기울기):** {slope:.4f} (결식률 1%p 증가 시 실천율 {slope:+.4f}%p 변화)
- **결정계수 (R²):** {r2:.4f} (변동 설명력 약 {r2 * 100:.2f}%)
- **MSE:** {mse:.4f} / **MAE:** {mae:.4f} / **RMSE:** {rmse:.4f}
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
    2. **인과관계의 한계:** 회귀분석은 두 변수의 관계를 설명하지만 원인과 결과를 증명하지 않습니다.
    3. **외부 요인의 영향:** 수면 시간, 학업 스트레스, 코로나19 등의 변수를 통제하지 못했습니다.
    4. **시간적 추세:** 두 지표가 연도별로 반대 방향으로 변화한 것이 결과에 영향을 미쳤을 수 있습니다.
    5. **예측력 검증 부족:** 동일한 데이터로 모델을 학습하고 평가했습니다.

    **개선 방향**
    - 더 긴 기간의 데이터 확보 및 개인별 설문자료 활용
    - 수면 시간과 학업 스트레스 등 추가 변수 분석
    - 새로운 데이터로 예측 성능 검증
    """)

# =====================================
# 13. 최종 발표 결론 + 사진
# =====================================
st.divider()
st.subheader("🎓 7. 최종 발표 결론")

# 분석 결과에 따라 결론 문장 자동 생성
if slope < 0:
    relationship_text = (
        f"아침식사 결식률이 1%p 증가할 때 "
        f"{activity}은 약 {abs(slope):.4f}%p 감소하는 경향을 보였다."
    )
elif slope > 0:
    relationship_text = (
        f"아침식사 결식률이 1%p 증가할 때 "
        f"{activity}은 약 {slope:.4f}%p 증가하는 경향을 보였다."
    )
else:
    relationship_text = (
        "아침식사 결식률과 신체활동 실천율 사이에 뚜렷한 선형 변화가 나타나지 않았다."
    )

if p < 0.05:
    p_text = (
        f"p-value는 {p:.4f}로 0.05보다 작아 통계적으로 유의한 "
        "선형 관계가 관찰되었다."
    )
else:
    p_text = (
        f"p-value는 {p:.4f}로 0.05보다 커 통계적으로 유의한 "
        "관계가 확인되었다고 보기 어렵다."
    )

if mse < baseline_mse and mae < baseline_mae:
    model_text = (
        "평균값 베이스라인과 비교했을 때 선형회귀모형의 MSE와 MAE가 "
        "모두 낮아, 이번 데이터에서는 더 작은 예측 오차를 보였다."
    )
else:
    model_text = (
        "평균값 베이스라인과 비교했을 때 선형회귀모형의 오차가 "
        "모든 지표에서 더 낮지는 않았다."
    )

# 결론과 사진을 좌우로 배치
conclusion_col, photo_col = st.columns([1.6, 1])

with conclusion_col:
    st.markdown("### 💡 핵심 결과")

    st.markdown(f"""
    이번 탐구에서는 2019년부터 2025년까지의 청소년 자료를 활용하여
    아침식사 결식률과 신체활동 실천율 사이의 관계를 분석하였다.

    **분석 결과**, {relationship_text}

    회귀모형의 결정계수(R²)는 **{r2:.4f}**로 나타나
    신체활동 실천율 변동의 약 **{r2 * 100:.2f}%**를 설명하였다.

    모델 평가 결과는 다음과 같다.

    - **MSE:** {mse:.4f}
    - **MAE:** {mae:.4f}
    - **RMSE:** {rmse:.4f}
    - **회귀계수:** {slope:.4f}
    - **p-value:** {p:.5f}

    {model_text}

    {p_text}

    다만 분석 자료가 7개 연도에 한정되어 있고 수면 시간이나
    학업 스트레스 등 다른 요인을 통제하지 못했다는 한계가 있다.
    따라서 아침식사 결식이 신체활동 감소의 직접적인 원인이라고
    단정할 수는 없다.

    이번 탐구를 통해 청소년의 식습관과 신체활동을 함께 살펴볼
    필요성을 확인했으며, 통계 결과를 해석할 때에는 수치뿐 아니라
    데이터의 한계도 고려해야 한다는 점을 알게 되었다.
    """)

with photo_col:
    st.markdown("### 📷 건강한 아침식사")

    breakfast_image_url = (
        "https://images.unsplash.com/"
        "photo-1490645935967-10de6ba17061"
        "?auto=format&fit=crop&w=900&q=85"
    )

    st.image(
        breakfast_image_url,
        caption="건강한 식습관의 중요성을 보여주는 아침식사 사진",
        use_container_width=True
    )

    st.info(
        "규칙적인 아침식사와 꾸준한 신체활동은 "
        "청소년의 건강한 생활습관을 위해 함께 살펴볼 필요가 있다."
    )

st.divider()

st.caption(
    "자료: 제공된 청소년건강행태조사 수치 | "
    "기간: 2019~2025년 | "
    "분석: 단순 선형회귀분석"
)
