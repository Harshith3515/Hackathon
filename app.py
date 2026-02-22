import streamlit as st
import plotly.graph_objects as go
from transformers import pipeline
import re
st.set_page_config(
    page_title="Multilingual Toxicity Detection",
    page_icon="🛡️",
    layout="wide"
)
st.markdown("""
<style>

body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}

.big-title {
    font-size: 42px;
    font-weight: 700;
    color: white;
}

.subtitle {
    font-size: 18px;
    color: #94a3b8;
    margin-bottom: 30px;
}

.card {
    padding: 20px;
    border-radius: 14px;
    background: #1e293b;
    box-shadow: 0 0 20px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}

.safe {
    border-left: 6px solid #22c55e;
}

.toxic {
    border-left: 6px solid #ef4444;
}

.lang-box {
    background: #0f172a;
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: #cbd5e1;
}

textarea {
    background-color: #0f172a !important;
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🛡️ Multilingual Social Media Abuse & Toxicity Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Based Real-Time Content Moderation Using Translation + Toxic-BERT</div>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    translator = pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")
    toxic_model = pipeline("text-classification", model="unitary/toxic-bert")
    return translator, toxic_model

translator, toxic_model = load_models()

def is_english(text):
    return bool(re.fullmatch(r"[A-Za-z0-9\s.,!?']+", text))

st.markdown("### ✍️ Enter Comment (Any Language)")
user_input = st.text_area("", height=120)

analyze_btn = st.button("🔍 Analyze Comment")
if analyze_btn:

    if user_input.strip() == "":
        st.warning("Please enter text.")
    else:

        
        if is_english(user_input):
            final_text = user_input
            language = "English"
            translated_flag = False
        else:
            final_text = translator(user_input)[0]['translation_text']
            language = "Non-English"
            translated_flag = True

        result = toxic_model(final_text)
        score = result[0]['score'] * 100
        label = result[0]['label']

        col1, col2 = st.columns([1.2, 1])

        with col1:
            if translated_flag:
                st.markdown(f"""
                <div class="lang-box">
                🔄 <b>Translated Text:</b> {final_text}
                </div>
                """, unsafe_allow_html=True)

            if "toxic" in label.lower():
                st.markdown(f"""
                <div class="card toxic">
                <h3>⚠️ Toxic Content Detected</h3>
                <p><b>Toxicity Score:</b> {round(score,2)}%</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="card safe">
                <h3>✅ Safe Content</h3>
                <p><b>Toxicity Score:</b> {round(score,2)}%</p>
                </div>
                """, unsafe_allow_html=True)

        with col2:

            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                number={'font': {'size': 40}},
                title={'text': "Toxicity Score (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#ef4444"},
                    'steps': [
                        {'range': [0, 30], 'color': "#22c55e"},
                        {'range': [30, 70], 'color': "#eab308"},
                        {'range': [70, 100], 'color': "#ef4444"}
                    ],
                }
            ))

            gauge.update_layout(
                paper_bgcolor="#1e293b",
                font={'color': "white"}
            )

            st.plotly_chart(gauge, use_container_width=True)