"""
Simple Streamlit app for emotion detection from handwriting.
Users can input handwriting features and get simple, clear mental health condition predictions.
"""

import joblib
from pathlib import Path
from PIL import Image
import numpy as np

import pandas as pd
import streamlit as st

from image_features import extract_features_from_image_pil

MODELS_DIR = Path("models")

# Mental health condition labels based on DASS scores
CONDITION_LABELS = {
    "depression": {
        0: "Normal",
        1: "Mild",
        2: "Moderate", 
        3: "Severe",
        4: "Extremely Severe"
    },
    "anxiety": {
        0: "Normal",
        1: "Mild",
        2: "Moderate",
        3: "Severe", 
        4: "Extremely Severe"
    },
    "stress": {
        0: "Normal",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Extremely Severe"
    }
}

# Color coding for conditions
CONDITION_COLORS = {
    "Normal": "🟢",
    "Mild": "🟡",
    "Moderate": "🟠",
    "Severe": "🔴",
    "Extremely Severe": "🔴"
}


@st.cache_resource
def load_models():
    """Load pre-trained models.

    Supports selection of model variant via `st.session_state['model_variant']`.
    Supported variants: 'original' (default), 'retrained', 'retrained_calibrated'.
    """
    models = {}
    feature_cols = None

    # Load feature columns
    feature_info_path = MODELS_DIR / "feature_columns.txt"
    if feature_info_path.exists():
        with open(feature_info_path, "r") as f:
            feature_cols = [line.strip() for line in f.readlines() if line.strip()]

    # Determine filename suffix from selected variant
    variant = st.session_state.get("model_variant", "original")
    suffix = ""
    if variant == "retrained":
        suffix = "_retrained"
    elif variant == "retrained_calibrated":
        suffix = "_retrained_calibrated"

    # Load models with suffix
    for condition in ["depression", "anxiety", "stress"]:
        model_path = MODELS_DIR / f"{condition}_model{suffix}.joblib"
        if model_path.exists():
            models[condition] = joblib.load(model_path)
        else:
            st.warning(f"⚠️ Model for {condition} not found for variant '{variant}'. Expected: {model_path}")

    return models, feature_cols


def validate_features(input_data, feature_cols):
    """Validate that extracted features are within reasonable ranges"""
    warnings = []
    
    # Expected ranges based on training data distribution
    expected_ranges = {
        "Air Time (seconds)": (0.5, 8.0),
        "Paper Time (seconds)": (1.0, 10.0),
        "Total Time (seconds)": (2.0, 15.0),
        "Number of on-paper strokes": (5, 25)
    }
    
    for col in feature_cols:
        if col in input_data and col in expected_ranges:
            value = input_data[col]
            min_val, max_val = expected_ranges[col]
            if value < min_val or value > max_val:
                warnings.append(f"{col}: {value:.2f} (expected range: {min_val}-{max_val})")
    
    return warnings


def predict_condition(models, feature_cols, input_data):
    """Make predictions using loaded models"""
    predictions = {}
    
    if not models or not feature_cols:
        return None
    
    # Validate features
    warnings = validate_features(input_data, feature_cols)
    
    # Ensure input_data has the right columns
    input_df = pd.DataFrame([input_data])
    
    # Ensure all required columns are present
    missing_cols = set(feature_cols) - set(input_df.columns)
    if missing_cols:
        st.error(f"Missing required features: {', '.join(missing_cols)}")
        return None
    
    for condition, model in models.items():
        if condition in ["depression", "anxiety", "stress"]:
            try:
                # Clip features to reasonable ranges to avoid extreme predictions
                for col in feature_cols:
                    if col in input_df.columns:
                        if "Time" in col:
                            input_df[col] = input_df[col].clip(0.1, 20.0)
                        elif "strokes" in col.lower():
                            input_df[col] = input_df[col].clip(1, 50)
                
                pred = model.predict(input_df[feature_cols])[0]

                # If model provides probabilities, include them
                probs = None
                classes = None
                try:
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(input_df[feature_cols])[0]
                        classes = getattr(model, "classes_", None)
                except Exception:
                    probs = None

                # Clamp prediction to valid range (0-4)
                pred = max(0, min(int(pred), 4))

                label = CONDITION_LABELS[condition].get(pred, "Unknown")
                predictions[condition] = {
                    "level": pred,
                    "label": label,
                    "emoji": CONDITION_COLORS.get(label, "⚪"),
                    "warnings": warnings,
                    "probs": probs,
                    "classes": classes
                }
            except Exception as e:
                st.error(f"Error predicting {condition}: {e}")
                predictions[condition] = None
    
    return predictions


def main():
    st.set_page_config(
        page_title="Mental Health Assessment from Handwriting",
        page_icon="✍️",
        layout="centered"
    )
    
    # Header
    st.title("✍️ Mental Health Assessment")
    st.markdown("### Analyze handwriting patterns to assess mental health conditions")
    st.markdown("---")
    
    # Model selection control
    st.sidebar.markdown("## 🔧 Model settings")
    model_variant = st.sidebar.selectbox(
        "Model variant:",
        ["original", "retrained", "retrained_calibrated"],
        index=2,
        help="Choose which saved model set to use for prediction"
    )
    # Help modal control
    if "show_variant_help" not in st.session_state:
        st.session_state["show_variant_help"] = False
    if st.sidebar.button("Help", key="variant_help_button"):
        st.session_state["show_variant_help"] = True
    # Informational text
    st.sidebar.info(
        "**About model variants:**\n\n"
        "• `original` — models trained with the initial demo binning (skewed classes).\n"
        "• `retrained` — models retrained with quantile-based balanced labels.\n"
        "• `retrained_calibrated` — retrained models with probability calibration (recommended).\n\n"
        "When available, the app displays class probabilities to indicate confidence (higher = more likely)."
    )

    # If help requested, show a modal (or fallback to expander)
    if st.session_state.get("show_variant_help"):
        try:
            with st.modal("About model variants"):
                st.markdown("""
                **Which model should I use?**

                - **original** — Models trained with the initial demo binning. These models reflect the original demo thresholds and may appear skewed toward higher severity.
                - **retrained** — Models retrained using quantile-based balanced labels (recommended when you want more evenly distributed classes).
                - **retrained_calibrated** — Retrained models with probability calibration; **recommended** for general use because probabilities are better calibrated and easier to interpret.

                **Important:** These models were trained on synthetic/demo data. Results are for informational purposes and are NOT a clinical diagnosis. For real evaluation, train or validate using your collected dataset.
                """)
                if st.button("Close", key="close_variant_help"):
                    st.session_state["show_variant_help"] = False
        except Exception:
            # Fallback if st.modal is not available in the Streamlit version
            with st.expander("About model variants"):
                st.markdown("""
                **Which model should I use?**

                - **original** — Models trained with the initial demo binning. These models reflect the original demo thresholds and may appear skewed toward higher severity.
                - **retrained** — Models retrained using quantile-based balanced labels (recommended when you want more evenly distributed classes).
                - **retrained_calibrated** — Retrained models with probability calibration; **recommended** for general use because probabilities are better calibrated and easier to interpret.

                **Important:** These models were trained on synthetic/demo data. Results are for informational purposes and are NOT a clinical diagnosis. For real evaluation, train or validate using your collected dataset.
                """)
                if st.button("Close help", key="close_variant_help2"):
                    st.session_state["show_variant_help"] = False
    # Persist variant selection
    st.session_state["model_variant"] = model_variant

    # Load models
    models, feature_cols = load_models()
    
    if not models:
        st.error("""
        **Models not found!** 
        
        Please train the models first by running:
        ```
        python train_models.py --demo
        ```
        This will create pre-trained models in the `models/` directory.
        """)
        return
    
    if not feature_cols:
        st.error("Feature columns information not found. Please retrain models.")
        return
    
    # Input method selection
    st.subheader("📝 Input Handwriting Features")
    input_method = st.radio(
        "Choose input method:",
        ["Upload Handwriting Image (PNG/JPG)", "Manual Entry", "Upload CSV File"],
        horizontal=False
    )
    
    input_data = {}
    
    if input_method == "Upload Handwriting Image (PNG/JPG)":
        st.markdown("**Upload a photo or scan of handwriting**")
        st.caption("The system will automatically extract features from your handwriting image")
        
        uploaded_image = st.file_uploader(
            "Choose an image file",
            type=["png", "jpg", "jpeg"],
            help="Upload a clear image of handwriting. Best results with: white paper, dark ink, good lighting"
        )
        
        if uploaded_image:
            # Display the image
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Handwriting Image")
            
            # Extract features from image
            with st.spinner("🔍 Analyzing handwriting image and extracting features..."):
                try:
                    features = extract_features_from_image_pil(image)
                    
                    st.success("✅ Features extracted successfully!")
                    
                    # Show extracted features
                    st.subheader("📊 Extracted Features")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Air Time", f"{features['Air Time (seconds)']} seconds")
                        st.metric("Paper Time", f"{features['Paper Time (seconds)']} seconds")
                    
                    with col2:
                        st.metric("Total Time", f"{features['Total Time (seconds)']} seconds")
                        st.metric("Number of Strokes", features['Number of on-paper strokes'])
                    
                    # Store features for prediction
                    input_data = features
                    
                    # Show note about image-based extraction
                    st.info("""
                    ℹ️ **Note:** Features are estimated from image analysis. 
                    For more accurate results, use actual timing data from digitizing tablets.
                    """)
                    
                except Exception as e:
                    st.error(f"❌ Error processing image: {str(e)}")
                    st.info("💡 Tips for better results:\n- Use clear, high-contrast images\n- Ensure handwriting is dark on light background\n- Avoid shadows and blur")
                    input_data = {}
    
    elif input_method == "Manual Entry":
        st.markdown("Enter the handwriting features below:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            input_data["Air Time (seconds)"] = st.number_input(
                "Air Time (seconds)",
                min_value=0.0,
                value=2.5,
                step=0.1,
                help="Time the pen was not touching the surface"
            )
            input_data["Paper Time (seconds)"] = st.number_input(
                "Paper Time (seconds)",
                min_value=0.0,
                value=5.0,
                step=0.1,
                help="Time the pen was touching the surface"
            )
        
        with col2:
            input_data["Total Time (seconds)"] = st.number_input(
                "Total Time (seconds)",
                min_value=0.0,
                value=7.5,
                step=0.1,
                help="Total time for the writing task"
            )
            input_data["Number of on-paper strokes"] = st.number_input(
                "Number of on-paper strokes",
                min_value=1,
                value=12,
                step=1,
                help="Number of strokes while pen was on paper"
            )
    
    else:  # Upload CSV
        uploaded_file = st.file_uploader(
            "Upload a CSV file with handwriting features",
            type=["csv"],
            help="CSV should contain columns: Air Time (seconds), Paper Time (seconds), Total Time (seconds), Number of on-paper strokes"
        )
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} record(s)")
            
            # Show preview
            if len(df) > 0:
                st.dataframe(df.head(), use_container_width=True)
                
                # Select which row to analyze
                if len(df) > 1:
                    row_idx = st.selectbox("Select row to analyze:", range(len(df)))
                else:
                    row_idx = 0
                
                # Extract features from selected row
                row = df.iloc[row_idx]
                for col in feature_cols:
                    if col in row:
                        input_data[col] = row[col]
                    else:
                        st.error(f"Missing column: {col}")
                        return
    
    # Predict button
    st.markdown("---")
    predict_button = st.button("🔍 Analyze Mental Health Condition", type="primary", use_container_width=True)
    
    if predict_button:
        if not input_data:
            st.warning("Please enter handwriting features first.")
            return
        
        # Check if all required features are present
        missing = set(feature_cols) - set(input_data.keys())
        if missing:
            st.error(f"Missing required features: {', '.join(missing)}")
            return
        
        # Make predictions
        with st.spinner("Analyzing handwriting patterns..."):
            predictions = predict_condition(models, feature_cols, input_data)
        
        if predictions:
            st.markdown("---")
            st.subheader("📊 Assessment Results")
            
            # Check for warnings
            has_warnings = any(
                pred_info and pred_info.get("warnings") 
                for pred_info in predictions.values()
            )
            
            if has_warnings:
                st.warning("⚠️ **Feature Validation Warning:** Some extracted features are outside typical ranges. Results may be less accurate.")
            
            # Find the condition with the highest severity level
            max_level = -1
            most_severe_condition = None
            all_normal = True
            
            for condition, pred_info in predictions.items():
                if pred_info:
                    level = pred_info.get("level", 0)
                    label = pred_info.get("label", "")
                    
                    # Check if not Normal
                    if label and label != "Normal":
                        all_normal = False
                        # Find the highest severity level
                        if level > max_level:
                            max_level = level
                            most_severe_condition = (condition, pred_info)
            
            # Display only the most severe condition
            if most_severe_condition:
                condition, pred_info = most_severe_condition
                level = pred_info["level"]
                label = pred_info["label"]
                emoji = pred_info["emoji"]
                condition_name = condition.capitalize()
                
                st.markdown("### 🎯 Primary Identified Condition:")
                
                # Color-coded result based on severity
                if label == "Mild":
                    st.warning(f"**{condition_name}**: {emoji} {label} (Level {level})")
                elif label == "Moderate":
                    st.warning(f"**{condition_name}**: {emoji} {label} (Level {level})")
                elif label == "Severe":
                    st.error(f"**{condition_name}**: {emoji} {label} (Level {level})")
                else:  # Extremely Severe
                    st.error(f"**{condition_name}**: {emoji} {label} (Level {level})")
                    
            elif all_normal:
                st.success("✅ **No conditions identified** - All assessments show Normal levels")
            else:
                st.info("No significant conditions detected.")
            
            # Summary
            st.markdown("---")
            # Show per-condition probabilities if available
            with st.expander("🔬 Model probabilities (per condition)"):
                st.caption("Probabilities express the model's confidence for each discrete class (0=Normal ... 4=Extremely Severe). Use these together with the label to understand uncertainty.")
                for condition, pred_info in predictions.items():
                    if not pred_info:
                        st.write(f"**{condition.capitalize()}**: Error during prediction")
                        continue
                    probs = pred_info.get("probs")
                    classes = pred_info.get("classes")
                    if probs is not None and classes is not None:
                        prob_df = pd.DataFrame({"class": classes, "probability": probs})
                        st.write(f"**{condition.capitalize()}**")
                        st.dataframe(prob_df, use_container_width=True)
                    else:
                        st.write(f"**{condition.capitalize()}**: Probability info not available for selected model.")
            st.info("""
            **Important Notes:**
            - This is a preliminary assessment based on handwriting analysis
            - Image-based analysis is less accurate than actual timing data
            - For accurate diagnosis, please consult with a qualified mental health professional
            - Results are for informational purposes only
            """)
            
            # Show input features used
            with st.expander("📋 Features Used for Analysis"):
                feature_df = pd.DataFrame([input_data])
                st.dataframe(feature_df, use_container_width=True)


if __name__ == "__main__":
    main()
