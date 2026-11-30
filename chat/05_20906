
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

        ("남학생", 2019, 34.6, 40.8, 69.3, 38.4),
        ("남학생", 2020, 35.5, 25.3, 50.7, 35.4),
        ("남학생", 2021, 37.0, 23.8, 47.8, 40.9),
        ("남학생", 2023, 39.7, 21.6, 48.2, 37.9),
        ("남학생", 2024, 40.2, 21.0, 48.1, 35.7),
        ("남학생", 2025, 41.9, 16.7, 42.2, 33.4),

        ("여학생", 2019, 36.9, 18.1, 42.8, 18.8),
        ("여학생", 2020, 39.2, 12.4, 27.9, 15.2),
        ("여학생", 2021, 39.1, 12.2, 29.8, 13.6),
        ("여학생", 2022, 40.7, 12.7, 31.2, 13.6),
        ("여학생", 2023, 42.6, 7.2, 19.7, 9.2),
        ("여학생", 2024, 44.7, 5.5, 17.1, 7.2),
        ("여학생", 2025, 45.3, 5.8, 14.9, 9.8),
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

gender = st.sidebar.selectbox(
    "분석 대상",
    ["전체", "남학생", "여학생"]
)

activity_options = [
    "하루 60분 주5일 이상 신체활동 실천율",
    "주3일 이상 고강도 신체활동 실천율",
    "주3일 이상 근력강화운동 실천율"
]

activity = st.sidebar.selectbox(
    "신체활동 지표",
    activity_options
)

# =====================================
# 4. 데이터 필터링
# =====================================
data = df[df["성별"] == gender].copy()
data = data.sort_values("연도").reset_index(drop=True)

x = data["아침식사 결식률"].to_numpy(dtype=float)
y = data[activity].to_numpy(dtype=float)

# =====================================
# 5. 회귀분석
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

# 오차 평가
mse = np.mean(residual ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(residual))

# 베이스라인
baseline_pred = np.full(len(y), np.mean(y))
baseline_mse = np.mean((y - baseline_pred) ** 2)
baseline_rmse = np.sqrt(baseline_mse)

# 예측값 및 잔차 저장
data["회귀 예측값"] = pred
data["잔차"] = residual

# =====================================
# 6. 핵심 통계
# =====================================
st.subheader("📌 1. 회귀분석 핵심 결과")

c1, c2, c3, c4 = st.columns(4)

c1.metric("회귀계수", f"{slope:.4f}")
c2.metric("결정계수 R²", f"{r2:.4f}")
c3.metric("MSE", f"{mse:.4f}")
c4.metric("RMSE", f"{rmse:.4f}")

st.markdown("### 📐 계산된 회귀식")

st.latex(
    rf"\hat{{Y}}={intercept:.4f}{slope:+.4f}X"
)

if slope < 0:
    st.info(
        f"아침식사 결식률이 1%p 증가할 때 "
        f"신체활동 실천율은 평균적으로 "
        f"{abs(slope):.2f}%p 감소하는 회귀 관계가 나타났습니다."
    )
else:
    st.info(
        f"아침식사 결식률이 1%p 증가할 때 "
        f"신체활동 실천율은 평균적으로 "
        f"{slope:.2f}%p 증가하는 회귀 관계가 나타났습니다."
    )

# =====================================
# 7. 실제값과 회귀선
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
    yaxis_title="신체활동 실천율 (%)",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# =====================================
# 8. 베이스라인 비교
# =====================================
st.divider()
st.subheader("📊 3. 베이스라인과 회귀모형 비교")

comparison = pd.DataFrame({
    "모델": ["평균값 베이스라인", "선형회귀모형"],
    "MSE": [baseline_mse, mse],
    "RMSE": [baseline_rmse, rmse]
})

st.dataframe(
    comparison.round(4),
    use_container_width=True,
    hide_index=True
)

fig2 = go.Figure()

fig2.add_trace(
    go.Bar(
        x=comparison["모델"],
        y=comparison["MSE"],
        marker_color=["#A0A0A0", "#00CC96"],
        text=comparison["MSE"].round(3),
        textposition="outside"
    )
)

fig2.update_layout(
    title="평균제곱오차(MSE) 비교",
    yaxis_title="MSE",
    height=380,
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

if mse < baseline_mse:
    st.success("회귀모형이 베이스라인보다 낮은 오차를 보입니다.")
else:
    st.warning("회귀모형이 베이스라인보다 낮은 오차를 보이지 않습니다.")

st.caption(
    "두 모델 모두 동일한 7개 연도 데이터에서 평가한 결과이며, "
    "새로운 데이터에 대한 예측 성능을 의미하지 않습니다."
)

# =====================================
# 9. 연도별 예측값과 잔차
# =====================================
st.divider()
st.subheader("🔍 4. 연도별 예측값 및 잔차")

result_table = data[
    [
        "연도",
        "성별",
        "아침식사 결식률",
        activity,
        "회귀 예측값",
        "잔차"
    ]
].copy()

result_table.columns = [
    "연도",
    "성별",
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
    height=350
)

st.plotly_chart(fig3, use_container_width=True)

# =====================================
# 10. 성별 회귀분석 비교
# =====================================
st.divider()
st.subheader("👥 5. 성별별 회귀분석 비교")

gender_results = []

for g in ["전체", "남학생", "여학생"]:

    temp = df[df["성별"] == g]

    gx = temp["아침식사 결식률"].to_numpy(dtype=float)
    gy = temp[activity].to_numpy(dtype=float)

    gr = stats.linregress(gx, gy)

    gpred = gr.intercept + gr.slope * gx
    gsse = np.sum((gy - gpred) ** 2)
    gsst = np.sum((gy - gy.mean()) ** 2)
    gr2 = 1 - gsse / gsst

    gender_results.append({
        "성별": g,
        "회귀계수": gr.slope,
        "절편": gr.intercept,
        "결정계수": gr2,
        "p-value": gr.pvalue
    })

gender_df = pd.DataFrame(gender_results)

st.dataframe(
    gender_df.round(4),
    use_container_width=True,
    hide_index=True
)

fig4 = go.Figure()

fig4.add_trace(
    go.Bar(
        x=gender_df["성별"],
        y=gender_df["결정계수"],
        marker_color=["#636EFA", "#EF553B", "#00CC96"],
        text=gender_df["결정계수"].apply(
            lambda v: f"{v:.2%}"
        ),
        textposition="outside"
    )
)

fig4.update_layout(
    title="성별별 결정계수 비교",
    yaxis_title="결정계수 R²",
    yaxis_range=[0, 1.1],
    height=400
)

st.plotly_chart(fig4, use_container_width=True)

# =====================================
# 11. 결과 자동 해석
# =====================================
st.divider()
st.subheader("💡 6. 회귀분석 결과 해석")

st.markdown(f"""
**분석 대상:** {gender}

**분석 지표:** {activity}

- 회귀계수: {slope:.4f}
- 결정계수: {r2:.4f}
- MSE: {mse:.4f}
- RMSE: {rmse:.4f}
- MAE: {mae:.4f}
- p-value: {p:.5f}
""")

st.markdown("### 결과 해석")

if slope < 0:
    st.write(
        f"아침식사 결식률이 1%p 증가할 때 "
        f"신체활동 실천율은 평균 {abs(slope):.2f}%p "
        "감소하는 회귀 관계가 나타났습니다."
    )
else:
    st.write(
        f"아침식사 결식률이 1%p 증가할 때 "
        f"신체활동 실천율은 평균 {slope:.2f}%p "
        "증가하는 회귀 관계가 나타났습니다."
    )

st.write(
    f"결정계수는 {r2:.4f}로, "
    f"신체활동 실천율의 연도별 변동 중 약 "
    f"{r2 * 100:.2f}%를 회귀모형이 설명합니다."
)

if p < 0.05:
    st.write("회귀계수는 5% 유의수준에서 통계적으로 유의합니다.")
else:
    st.write("회귀계수는 5% 유의수준에서 통계적으로 유의하지 않습니다.")

# =====================================
# 12. 분석의 한계
# =====================================
st.divider()
st.subheader("⚠️ 7. 분석의 한계 및 개선 방향")

with st.expander("분석의 한계 자세히 보기", expanded=True):

    st.markdown("""
    1. **데이터 개수의 한계:** 2019~2025년 7개 연도만 분석했습니다.
    2. **인과관계의 한계:** 회귀분석은 두 변수의 관계를 설명하지만 원인과 결과를 증명하지 않습니다.
    3. **외부 요인의 영향:** 수면 시간, 학업 스트레스, 코로나19 등의 변수를 통제하지 못했습니다.
    4. **시간적 추세:** 두 지표가 연도별로 반대 방향으로 변화한 것이 결과에 영향을 미쳤을 수 있습니다.
    5. **예측력 검증 부족:** 동일한 데이터로 모델을 학습하고 평가했습니다.

    **개선 방향**

    - 더 긴 기간의 데이터 확보
    - 개인별 설문자료 활용
    - 수면 시간과 학업 스트레스 등 추가 변수 분석
    - 시간적 추세를 고려한 분석
    - 새로운 데이터로 예측 성능 검증
    """)

# =====================================
# 13. 최종 결론
# =====================================
st.divider()
st.subheader("🎓 8. 최종 발표 결론")

st.markdown(f"""
이번 탐구에서는 청소년의 아침식사 결식률과
신체활동 실천율의 관계를 알아보기 위해
단순 선형회귀분석을 실시했습니다.

분석 결과 현재 선택된 대상인 **{gender}**의
회귀계수는 **{slope:.4f}**, 결정계수는 **{r2:.4f}**로 나타났습니다.

이는 아침식사 결식률과 신체활동 실천율 사이에
{"음의" if slope < 0 else "양의"} 회귀 관계가 있음을 의미합니다.

다만 분석 자료가 7개 연도에 한정되어 있고,
다른 생활습관 요인을 통제하지 못했다는 한계가 있습니다.

따라서 향후 더 다양한 자료와 변수를 활용한
추가 분석이 필요합니다.
""")

st.divider()

st.caption(
    "자료: 제공된 청소년건강행태조사 수치 | "
    "기간: 2019~2025년 | "
    "분석: 단순 선형회귀분석"
)
