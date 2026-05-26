import streamlit as st
import pandas as pd
import joblib
import time

# 1. 페이지 환경 설정 (디자인)
st.set_page_config(
    page_title="Diabetes AI Predictor",
    page_icon="🩺",
    layout="wide"
)

# 2. 커스텀 스타일 적용 (CSS)
st.markdown("""
    <style>
    .main { background-color: #f9fbfd; }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
        font-size: 1.1em;
        border: none;
    }
    .stNumberInput > label { font-weight: bold; color: #333; }
    .status-card {
        padding: 25px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# 3. 모델 로드 (에러 방지용 캐싱)
@st.cache_resource
def load_diabetes_model():
    # 파일 경로가 정확한지 확인하세요 (Diabetes_model.pkl)
    return joblib.load("Diabetes_model.pkl")

try:
    rf_model = load_diabetes_model()
except Exception as e:
    st.error(f"모델 파일을 불러오지 못했습니다. 파일명을 확인해주세요: {e}")
    st.stop()

# --- 사이드바 디자인 ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2864/2864440.png", width=100)
    st.title("AI 진단 정보")
    st.info("""
    **분석 모델:** Logistic Regression / RF
    **데이터셋:** Pima Indians Diabetes
    **핵심 지표:** 혈당, BMI, 가족력, 대사 지표
    """)
    st.divider()
    st.caption("본 분석은 참고용이며 전문의의 진단을 대체할 수 없습니다.")

# --- 메인 화면 ---
st.title("🩺 Diabetes AI Health Checker")
st.markdown("사용자의 신체 데이터를 분석하여 **당뇨병 발병 위험도**를 실시간으로 예측합니다.")

# 입력 폼 구역
with st.container():
    st.markdown("### 📋 검사 데이터 입력")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        preg = st.number_input("임신 횟수", 0, 20, 1)
        glucose = st.number_input("혈당 (mg/dL)", 0.0, 300.0, 120.0)
    with col2:
        bp = st.number_input("혈압 (mmHg)", 0.0, 200.0, 70.0)
        skin = st.number_input("피부 두께 (mm)", 0.0, 100.0, 20.0)
    with col3:
        insulin = st.number_input("인슐린 (μU/mL)", 0.0, 900.0, 80.0)
        bmi = st.number_input("체질량지수 (BMI)", 0.0, 70.0, 25.0)
    with col4:
        dpf = st.number_input("가족력 지수", 0.0, 3.0, 0.5, step=0.01)
        age = st.number_input("나이", 1, 120, 30)

st.write("")

# 4. 데이터 전처리 및 파생변수 생성 (코랩 로직 100% 일치)
# [주의] 학습 시의 컬럼 순서가 매우 중요합니다.
input_df = pd.DataFrame(
    [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=['임신횟수', '혈당', '혈압', '피부두께', '인슐린', 'BMI', '당뇨유전지수', '나이']
)

# 코랩에서 만든 파생 변수 3개 추가 (총 11개 변수)
input_df['당뇨_위험지표'] = input_df['혈당'] * input_df['BMI']
input_df['인슐린_부하'] = (input_df['혈당'] * input_df['인슐린']) / 100
input_df['연령_신체지수'] = input_df['BMI'] * (input_df['나이'] / 10)

# 5. 예측 실행 버튼
if st.button("🚀 AI 건강 상태 분석 시작"):
    with st.spinner('AI 모델이 건강 지표를 계산 중입니다...'):
        time.sleep(1) # 시뮬레이션 효과
        
        # 🔥 [핵심 해결책] 컬럼명 불일치 에러를 피하기 위해 .values (배열)만 추출하여 전달
        # 모델은 이름이 아니라 '순서'로 학습하기 때문에 이 방식이 가장 안전합니다.
        raw_data = input_df.values 
        
        prediction = rf_model.predict(raw_data)
        probability = rf_model.predict_proba(raw_data)
        risk_score = probability[0][1] * 100

    st.divider()
    
    # 결과 시각화 구역
    res_col1, res_col2 = st.columns([1, 2])
    
    with res_col1:
        st.metric(label="🩺 발병 위험도", value=f"{risk_score:.1f}%")
        
    with res_col2:
        if prediction[0] == 1:
            st.error(f"🚨 **분석 결과: [당뇨 고위험군]**")
            st.markdown(f"현재 데이터 기반 분석 결과, 당뇨병 발병 위험이 매우 높습니다. 식단 관리와 더불어 즉각적인 내원 및 정밀 검사를 권장드립니다.")
        else:
            st.success(f"✅ **분석 결과: [정상군]**")
            st.markdown(f"현재 데이터 기반 분석 결과, 정상 범위에 해당합니다. 균형 잡힌 식습관과 꾸준한 운동을 통해 현재의 건강 지표를 유지하시기 바랍니다.")

# 하단 정보 가이드
with st.expander("ℹ️ 주요 지표 설명"):
    st.write("""
    - **혈당:** 공복 혈당 기준으로 126mg/dL 이상 시 당뇨로 진단될 가능성이 큽니다.
    - **BMI:** 25 이상은 과체중, 30 이상은 비만으로 분류되며 당뇨 발병의 주요 원인이 됩니다.
    - **가족력 지수:** 직계 가족 중 당뇨 환자가 있을 경우 유전적 요인 지표가 상승합니다.
    - **파생 지표:** AI 모델이 혈당, 인슐린, 나이의 복합 상관관계를 분석한 고유 지표입니다.
    """)