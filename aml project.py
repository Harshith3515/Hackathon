import streamlit as st
import plotly.graph_objects as go
from transformers import pipeline
st.set_page_config(
    page_title="ToxiGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>

body {
    background-color: #0e1117;
}

.big-title {
    font-size: 42px;
    font-weight: 700;
    color: white;
}

.subtitle {
    font-size: 20px;
    color: #aaaaaa;
    margin-bottom: 30px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    background: #1f2937;
    box-shadow: 0 0 20px rgba(255,75,75,0.2);
    margin-bottom: 20px;
}

.safe-card {
    border-left: 5px solid #00ff99;
}

.toxic-card {
    border-left: 5px solid #ff4b4b;
}

</style>
""", unsafe_allow_html=True)
st.markdown('<div class="big-title">🛡️ ToxiGuard - Social Media Abuse Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Real-Time Multilingual Toxicity Detection System</div>', unsafe_allow_html=True)
@st.cache_resource
def load_model():
    return pipeline("text-classification", model="cardiffnlp/twitter-xlm-roberta-base-toxic")

model = load_model()
st.markdown("### ⚡ Quick Demo Tests")

colA, colB, colC = st.columns(3)

if colA.button("🚨 Test Toxic"):
    comment = "You are stupid"
elif colB.button("😊 Test Safe"):
    comment = "Have a nice day"
elif colC.button("💀 Test Severe"):
    comment = "Go kill yourself"
else:
    comment = ""


user_input = st.text_area("✍️ Enter Comment to Analyze", value=comment)

if st.button("🔎 Analyze Comment"):

    if user_input.strip() == "":
        st.warning("Please enter a comment first.")
    else:
        result = model(user_input)
        label = result[0]['label']
        score = result[0]['score'] * 100

        col1, col2 = st.columns([1,1])

        
        with col1:
            if "toxic" in label.lower():
                st.markdown(f"""
                <div class="result-card toxic-card">
                    <h3>⚠️ Toxic Content Detected</h3>
                    <p>Confidence: {round(score,2)}%</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card safe-card">
                    <h3>✅ Safe Content</h3>
                    <p>Confidence: {round(score,2)}%</p>
                </div>
                """, unsafe_allow_html=True)

        
        with col2:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={'text': "Toxicity Score (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#ff4b4b"},
                    'steps': [
                        {'range': [0, 30], 'color': "#1f2937"},
                        {'range': [30, 70], 'color': "#facc15"},
                        {'range': [70, 100], 'color': "#ff4b4b"}
                    ],
                }
            ))
            st.plotly_chart(gauge, use_container_width=True)

        st.markdown("### 🧠 AI Explanation")

        if "toxic" in label.lower():
            st.info("The AI model detected harmful, abusive, or aggressive patterns in the comment.")
        else:
            st.success("The comment appears safe with no harmful language patterns detected.")