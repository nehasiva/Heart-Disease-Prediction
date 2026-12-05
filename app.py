
import gradio as gr
import pandas as pd
import joblib

# ==========================================
# LOAD TRAINED PIPELINE
# ==========================================

model = joblib.load("heart_disease_pipeline.pkl")


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_heart_disease(
    age, sex, cp, trestbps, chol,
    fbs, restecg, thalach, exang,
    oldpeak, slope, ca, thal
):

    try:
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]
        class_index = list(model.classes_).index(prediction)
        confidence = probabilities[class_index] * 100

        if prediction == 1:
            result = """
            <div class="prediction-positive">
                <div class="result-icon">!</div>
                <h2>Heart Disease Detected</h2>
                <p>The model predicts the positive class.</p>
            </div>
            """
        else:
            result = """
            <div class="prediction-negative">
                <div class="result-icon">✓</div>
                <h2>No Heart Disease Detected</h2>
                <p>The model predicts the negative class.</p>
            </div>
            """

        confidence_result = f"{confidence:.2f}%"

        explanation = (
            "This is a machine learning prediction based on "
            "the supplied input values. It is not a medical diagnosis."
        )

        return result, confidence_result, explanation

    except Exception as e:
        return (
            "### Prediction Error",
            "Unavailable",
            str(e)
        )


# ==========================================
# PREMIUM CHARCOAL & GOLD CSS
# ==========================================

custom_css = """

.gradio-container {
    background: #18181B !important;
    color: #FAFAF9 !important;
    max-width: 1250px !important;
    margin: auto !important;
}

body {
    background: #18181B !important;
}

.hero {
    background: linear-gradient(135deg, #27272A, #18181B);
    border: 1px solid #8B713A;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-bottom: 22px;
}

.hero-icon {
    font-size: 45px;
    color: #D4A853;
}

.hero h1 {
    color: #F2D18B;
    font-size: 34px;
    letter-spacing: 3px;
    margin: 10px 0;
}

.hero p {
    color: #A1A1AA;
    letter-spacing: 2px;
    font-size: 12px;
}

.section-heading {
    color: #F2D18B !important;
    font-size: 20px !important;
    font-weight: 700 !important;
}

.panel {
    background: #242427 !important;
    border: 1px solid #49413A !important;
    border-radius: 15px !important;
    padding: 18px !important;
}

.metric-card {
    background: #27272A;
    border: 1px solid #66532F;
    border-radius: 13px;
    padding: 17px;
    text-align: center;
}

.metric-card h2 {
    color: #F2D18B;
    font-size: 26px;
    margin: 5px;
}

.metric-card p {
    color: #A1A1AA;
    font-size: 12px;
}

label {
    color: #E4E4E7 !important;
}

input, textarea {
    background: #303034 !important;
    color: #FAFAF9 !important;
    border-color: #57534E !important;
}

button.gold-button {
    background: linear-gradient(90deg, #B68A3A, #F2D18B) !important;
    color: #18181B !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    min-height: 52px !important;
}

button.gold-button:hover {
    background: #F2D18B !important;
}

.prediction-positive,
.prediction-negative {
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    margin: 8px 0;
}

.prediction-positive {
    background: #382323;
    border: 1px solid #DC7777;
    color: #FCA5A5;
}

.prediction-negative {
    background: #24352A;
    border: 1px solid #79B78A;
    color: #A7F3B8;
}

.result-icon {
    font-size: 30px;
    font-weight: bold;
}

.prediction-positive h2,
.prediction-negative h2 {
    font-size: 21px;
}

.footer {
    text-align: center;
    color: #A1A1AA;
    font-size: 12px;
    padding: 20px;
    border-top: 1px solid #3F3F46;
    margin-top: 20px;
}

"""


# ==========================================
# BUILD PREMIUM DASHBOARD
# ==========================================

with gr.Blocks(
    theme=gr.themes.Base(
        primary_hue="yellow",
        secondary_hue="stone",
        neutral_hue="zinc"
    ),
    css=custom_css,
    title="HeartCare AI Dashboard"
) as demo:

    # HEADER

    gr.HTML("""
    <div class="hero">
        <div class="hero-icon">♥</div>
        <h1>HEARTCARE AI</h1>
        <p>INTELLIGENT HEART HEALTH ANALYTICS</p>
    </div>
    """)

    # DASHBOARD METRICS

    with gr.Row():

        gr.HTML("""
        <div class="metric-card">
            <h2>13</h2>
            <p>PATIENT INPUT FEATURES</p>
        </div>
        """)

        gr.HTML("""
        <div class="metric-card">
            <h2>86.89%</h2>
            <p>TEST SET ACCURACY</p>
        </div>
        """)

        gr.HTML("""
        <div class="metric-card">
            <h2>LR</h2>
            <p>LOGISTIC REGRESSION</p>
        </div>
        """)

    gr.Markdown("## 01 — Patient Information")

    gr.Markdown(
        "Enter the required information to generate a prediction."
    )

    with gr.Group(elem_classes="panel"):

        with gr.Row():

            with gr.Column():

                gr.Markdown("### Personal Information")

                age = gr.Number(
                    label="Age",
                    value=55,
                    minimum=1,
                    maximum=120
                )

                sex = gr.Dropdown(
                    choices=[
                        ("Female", 0),
                        ("Male", 1)
                    ],
                    value=1,
                    label="Sex"
                )

                cp = gr.Dropdown(
                    choices=[
                        ("Typical Angina", 1),
                        ("Atypical Angina", 2),
                        ("Non-Anginal Pain", 3),
                        ("Asymptomatic", 4)
                    ],
                    value=2,
                    label="Chest Pain Type"
                )

                trestbps = gr.Number(
                    label="Resting Blood Pressure",
                    value=130
                )

                chol = gr.Number(
                    label="Serum Cholesterol",
                    value=240
                )

                fbs = gr.Dropdown(
                    choices=[
                        ("False", 0),
                        ("True", 1)
                    ],
                    value=0,
                    label="Fasting Blood Sugar > 120 mg/dl"
                )

            with gr.Column():

                gr.Markdown("### Cardiac Measurements")

                restecg = gr.Dropdown(
                    choices=[
                        ("Normal", 0),
                        ("ST-T Abnormality", 1),
                        ("LV Hypertrophy", 2)
                    ],
                    value=0,
                    label="Resting ECG"
                )

                thalach = gr.Number(
                    label="Maximum Heart Rate",
                    value=150
                )

                exang = gr.Dropdown(
                    choices=[
                        ("No", 0),
                        ("Yes", 1)
                    ],
                    value=0,
                    label="Exercise-Induced Angina"
                )

                oldpeak = gr.Number(
                    label="ST Depression (Oldpeak)",
                    value=1.0
                )

                slope = gr.Dropdown(
                    choices=[
                        ("Upsloping", 1),
                        ("Flat", 2),
                        ("Downsloping", 3)
                    ],
                    value=1,
                    label="Slope"
                )

                ca = gr.Dropdown(
                    choices=[
                        (str(i), i) for i in range(4)
                    ],
                    value=0,
                    label="Number of Major Vessels"
                )

                thal = gr.Dropdown(
                    choices=[
                        ("Normal (3)", 3),
                        ("Fixed Defect (6)", 6),
                        ("Reversible Defect (7)", 7)
                    ],
                    value=3,
                    label="Thal"
                )

    # PREDICTION BUTTON

    gr.Markdown("---")

    predict_button = gr.Button(
        "GENERATE HEART HEALTH PREDICTION",
        variant="primary",
        elem_classes="gold-button"
    )

    # RESULTS SECTION

    gr.Markdown("## 02 — Prediction Analysis")

    with gr.Group(elem_classes="panel"):

        prediction_output = gr.HTML(
            label="Prediction Result"
        )

        confidence_output = gr.Textbox(
            label="Model Confidence",
            interactive=False
        )

        explanation_output = gr.Textbox(
            label="Analysis Information",
            interactive=False,
            lines=2
        )

    # CONNECT PREDICTION FUNCTION

    predict_button.click(
        fn=predict_heart_disease,
        inputs=[
            age, sex, cp, trestbps, chol,
            fbs, restecg, thalach, exang,
            oldpeak, slope, ca, thal
        ],
        outputs=[
            prediction_output,
            confidence_output,
            explanation_output
        ]
    )

    # FOOTER

    gr.HTML("""
    <div class="footer">
        <p>HEARTCARE AI | MACHINE LEARNING PROJECT</p>
        <p>Built with Python, Scikit-learn and Gradio</p>
        <p>
        Educational use only. Not a medical diagnostic system.
        </p>
    </div>
    """)


# ==========================================
# LAUNCH
# ==========================================

if __name__ == "__main__":
    demo.launch()
