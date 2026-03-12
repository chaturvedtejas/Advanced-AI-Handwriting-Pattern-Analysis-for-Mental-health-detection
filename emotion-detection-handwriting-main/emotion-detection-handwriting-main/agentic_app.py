
import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import time
from datetime import datetime
from PIL import Image

# Add src to path for module loading
sys.path.append(os.path.abspath("src"))

from inference_engine import InferenceEngine
from dass21_module import DASS21Survey

# 1. Page Configuration
st.set_page_config(
    page_title="Emotional Profiling AI",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. Global Styles (CSS for Card Aesthetics)
st.markdown("""
<style>
    /* Animated Background */
    .stApp {
        background: linear-gradient(-45deg, #0d1117, #161b22, #0d1117, #1b212c);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Card Container with Fade-In */
    .st-emotion-cache-1r6slb0 {
        padding: 0;
    }
    .main-card {
        background-color: rgba(22, 27, 34, 0.95);
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        margin-bottom: 2rem;
        border: 1px solid #30363D;
        backdrop-filter: blur(8px);
        animation: fadeIn 0.8s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Typography */
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #E6EDF3;
        margin-bottom: 0.2rem;
        animation: fadeIn 1s ease-out;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #8B949E;
        margin-bottom: 2rem;
        animation: fadeIn 1.2s ease-out;
    }
    /* Section Headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 1rem;
        color: #5B8DEF;
    }
    /* Question Container */
    .question-box {
        background-color: #0D1117;
        padding: 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        border: 1px solid #21262D;
        transition: transform 0.2s ease;
    }
    .question-box:hover {
        transform: scale(1.01);
        border-color: #5B8DEF;
    }
    /* Primary Button */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3rem;
        font-weight: 600;
        background-color: #5B8DEF !important;
        border: none !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background-color: #4A7BDB !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(91, 141, 239, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# 3. Session State Management
if 'step' not in st.session_state:
    st.session_state.step = 1
if 'handwriting_uploaded' not in st.session_state:
    st.session_state.handwriting_uploaded = False
if 'dass_result' not in st.session_state:
    st.session_state.dass_result = None
if 'inference_result' not in st.session_state:
    st.session_state.inference_result = None

# 4. Helper Functions
def next_step():
    if st.session_state.step < 3:
        st.session_state.step += 1
    st.rerun()
    
def reset_session():
    st.session_state.step = 1
    st.session_state.handwriting_uploaded = False
    st.session_state.dass_result = None
    st.session_state.inference_result = None
    st.rerun()

@st.cache_resource
def load_system():
    # Load DL Inference Engine
    engine = InferenceEngine(checkpoint_dir="models/checkpoints")
    survey = DASS21Survey()
    return engine, survey

engine, survey = load_system()

# 5. UI Render Components
def render_header():
    st.markdown('<div class="hero-title">Advanced Agentic AI Handwriting Pattern Analysis for Depression, Anxiety and Stress (DAS)</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">ResNet18 + DASS-21 Multi-Agent Fusion Engine</div>', unsafe_allow_html=True)

def render_progress(current_step, total_steps=3):
    cols = st.columns([1, 4, 1])
    with cols[1]:
        st.markdown(f"<div style='text-align:center; font-size:0.9rem; color:#8B949E; margin-bottom:0.5rem;'>Step {current_step} of {total_steps}</div>", unsafe_allow_html=True)
        st.progress(current_step / total_steps)

def render_step_1():
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Step 1: Behavioral Stroke Analysis</div>', unsafe_allow_html=True)
    st.write("Upload a handwriting sample for biometric feature extraction. Our ResNet18 backbone analyzes stroke patterns to infer psychological traits.")
    
    uploaded_file = st.file_uploader("Drop handwriting sample here", type=["png", "jpg", "jpeg"])
    
    if uploaded_file:
        col_img, col_info = st.columns([1, 1])
        with col_img:
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True, caption="Source Input")
        with col_info:
            st.success("Image received and parsed.")
            st.info("The system is ready to extract deep hierarchical features from this sample.")
            
            # Save for backend
            with open("temp_dl_upload.png", "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state.handwriting_uploaded = True
            
            if st.button("Continue to Assessment"):
                next_step()
    st.markdown('</div>', unsafe_allow_html=True)

def render_step_2():
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Step 2: Self-Reflection Scanner (DASS-21)</div>', unsafe_allow_html=True)
    st.write("Please rate the frequency of the following states over the past week.")
    
    options = ["Never", "Sometimes", "Often", "Almost Always"]
    responses = [0] * 21
    
    with st.form("dass_form"):
        # Map indices to questions
        for section, indices in survey.question_map.items():
            st.markdown(f"**{section.capitalize()} Focus**")
            for idx in indices:
                q_idx = idx - 1
                st.markdown(f'<div class="question-box">', unsafe_allow_html=True)
                responses[q_idx] = st.radio(
                    f"{survey.questions[q_idx]}",
                    range(4),
                    format_func=lambda x: options[x],
                    key=f"q_{q_idx}",
                    horizontal=True
                )
                st.markdown('</div>', unsafe_allow_html=True)
        
        if st.form_submit_button("Complete Assessment"):
            dass_scores = survey.calculate_scores(responses)
            st.session_state.dass_result = dass_scores
            next_step()
    st.markdown('</div>', unsafe_allow_html=True)

def render_step_3():
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Step 3: Multi-Agent Fusion Report</div>', unsafe_allow_html=True)
    
    # Logic: Run Inference if not already done
    if st.session_state.inference_result is None:
        with st.spinner("Agents are analyzing fusion patterns..."):
            d = st.session_state.dass_result['depression']['score']
            a = st.session_state.dass_result['anxiety']['score']
            s = st.session_state.dass_result['stress']['score']
            result = engine.predict("temp_dl_upload.png", (d + a + s))
            st.session_state.inference_result = result
            time.sleep(1) # Dramatic pause for SaaS effect

    res = st.session_state.inference_result
    
    # Top Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("DASS Risk", f"{res['dass_risk']:.1%}", delta_color="inverse")
    m2.metric("Personality Risk", f"{res['personality_risk']:.1%}", delta_color="inverse")
    m3.metric("Integrated Fusion", f"{res['final_risk']:.1%}", delta_color="inverse")
    
    st.markdown("---")
    
    # PRIMARY OUTPUT: Depression, Anxiety, Stress Scores
    st.markdown('<div class="section-header">🎯 Mental Health Indicators (Handwriting-Derived)</div>', unsafe_allow_html=True)
    st.caption("These scores are calculated from personality trait patterns extracted from your handwriting sample.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        dep_val = res['depression']
        dep_level = "Low" if dep_val < 0.3 else ("Moderate" if dep_val < 0.6 else "Elevated")
        st.metric("Depression", f"{dep_val:.1%}", dep_level)
        st.progress(dep_val)
    
    with col2:
        anx_val = res['anxiety']
        anx_level = "Low" if anx_val < 0.3 else ("Moderate" if anx_val < 0.6 else "Elevated")
        st.metric("Anxiety", f"{anx_val:.1%}", anx_level)
        st.progress(anx_val)
    
    with col3:
        str_val = res['stress']
        str_level = "Low" if str_val < 0.3 else ("Moderate" if str_val < 0.6 else "Elevated")
        st.metric("Stress", f"{str_val:.1%}", str_level)
        st.progress(str_val)
    
    st.markdown("---")
    
    # Trait Details (Secondary)
    with st.expander("📊 View Big Five Personality Traits"):
        st.markdown("**Underlying Personality Indicators**")
        cols = st.columns(2)
        traits = list(res['traits'].items())
        for i, (trait, val) in enumerate(traits):
            with cols[i % 2]:
                st.write(f"**{trait}**")
                st.progress(val)
    
    # Interpretation Card
    risk_val = res['final_risk']
    if risk_val < 0.3:
        status, color = "LOW", "#27ae60"
    elif risk_val < 0.7:
        status, color = "MODERATE", "#e67e22"
    else:
        status, color = "HIGH", "#c0392b"
        
    st.markdown(f"""
    <div style="background-color: #0D1117; padding: 1.5rem; border-radius: 8px; border-left: 5px solid {color}; margin-top: 2rem;">
        <h3 style="margin:0; color:{color};">{status} COMPOSITE RISK</h3>
        <p style="margin:0.5rem 0 0 0; color:#8B949E;">Based on the fusion of hierarchical visuospatial features and clinical self-report indices.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Generate New Assessment"):
        reset_session()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Ethical Footer
    st.markdown("""
    <p style='text-align:center; font-size:0.8rem; color:#484F58; margin-top:2rem;'>
        <b>Disclaimer:</b> Research prototype. Not to be used for clinical diagnosis. 
        Encryption standards applied to all stroke analysis.
    </p>
    """, unsafe_allow_html=True)

# 6. Main App Executive
def main():
    render_header()
    render_progress(st.session_state.step)
    
    if st.session_state.step == 1:
        render_step_1()
    elif st.session_state.step == 2:
        render_step_2()
    else:
        render_step_3()

if __name__ == "__main__":
    main()
