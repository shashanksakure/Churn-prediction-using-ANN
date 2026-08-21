from flask import Flask, request, render_template_string
import numpy as np
import pickle
import os

# ============================================================
# FLASK APP
# ============================================================
app = Flask(__name__)

# ============================================================
# LOAD ANN MODEL
# ============================================================
MODEL_PATH = "ANN.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    model_loaded = True
except Exception as e:
    model = None
    model_loaded = False
    model_error = str(e)


# ============================================================
# HTML + CSS
# Everything is inside app.py
# ============================================================
HTML = """
<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>ANN Prediction System</title>

    <style>

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: "Segoe UI", Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            background:
                radial-gradient(circle at top left, #23395d 0%, transparent 35%),
                radial-gradient(circle at bottom right, #123c69 0%, transparent 35%),
                #08111f;

            color: #ffffff;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 30px 15px;
        }

        .container {
            width: 100%;
            max-width: 1100px;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 25px;
            backdrop-filter: blur(15px);
            box-shadow: 0 25px 70px rgba(0,0,0,0.45);
            overflow: hidden;
        }

        /* ================= HEADER ================= */

        .header {
            padding: 35px 40px;
            background: linear-gradient(
                135deg,
                #2563eb,
                #7c3aed
            );

            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
        }

        .header-content h1 {
            font-size: 32px;
            margin-bottom: 8px;
        }

        .header-content p {
            color: #e5e7eb;
            font-size: 15px;
        }

        .ann-icon {
            width: 70px;
            height: 70px;
            border-radius: 20px;
            background: rgba(255,255,255,0.18);
            display: flex;
            justify-content: center;
            align-items: center;
            font-size: 35px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        /* ================= CONTENT ================= */

        .content {
            padding: 40px;
        }

        .section-title {
            font-size: 22px;
            margin-bottom: 8px;
        }

        .section-description {
            color: #aeb9ca;
            margin-bottom: 30px;
            font-size: 14px;
        }

        /* ================= FORM ================= */

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 22px;
        }

        .input-group {
            display: flex;
            flex-direction: column;
        }

        .input-group label {
            margin-bottom: 8px;
            font-size: 14px;
            font-weight: 600;
            color: #dbeafe;
        }

        .input-group input,
        .input-group select {
            width: 100%;
            padding: 14px 16px;
            border: 1px solid #334155;
            border-radius: 12px;
            background: #111c2e;
            color: white;
            outline: none;
            font-size: 15px;
            transition: 0.3s;
        }

        .input-group input:focus,
        .input-group select:focus {
            border-color: #6366f1;
            box-shadow: 0 0 0 3px rgba(99,102,241,0.18);
        }

        .input-group input::placeholder {
            color: #64748b;
        }

        /* ================= BUTTON ================= */

        .button-container {
            margin-top: 30px;
        }

        .predict-btn {
            width: 100%;
            padding: 16px;
            border: none;
            border-radius: 13px;

            background: linear-gradient(
                135deg,
                #2563eb,
                #7c3aed
            );

            color: white;
            font-size: 16px;
            font-weight: 700;

            cursor: pointer;
            transition: all 0.3s ease;

            box-shadow: 0 10px 25px rgba(37,99,235,0.25);
        }

        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 30px rgba(124,58,237,0.35);
        }

        /* ================= RESULT ================= */

        .result {
            margin-top: 30px;
            padding: 25px;

            border-radius: 15px;

            background: rgba(34,197,94,0.10);
            border: 1px solid rgba(34,197,94,0.35);

            text-align: center;
        }

        .result-title {
            color: #86efac;
            font-size: 14px;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .result-value {
            font-size: 30px;
            font-weight: 800;
            color: #ffffff;
        }

        /* ================= ERROR ================= */

        .error {
            margin-top: 25px;
            padding: 18px;

            border-radius: 12px;

            background: rgba(239,68,68,0.12);
            border: 1px solid rgba(239,68,68,0.35);

            color: #fca5a5;
            text-align: center;
        }

        /* ================= FOOTER ================= */

        .footer {
            text-align: center;
            padding: 20px;
            color: #64748b;
            font-size: 13px;
            border-top: 1px solid rgba(255,255,255,0.07);
        }

        /* ================= INFO CARDS ================= */

        .info-cards {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin-bottom: 35px;
        }

        .info-card {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            padding: 18px;
            border-radius: 15px;
        }

        .info-card h3 {
            font-size: 14px;
            color: #93c5fd;
            margin-bottom: 5px;
        }

        .info-card p {
            font-size: 13px;
            color: #94a3b8;
        }

        /* ================= MOBILE ================= */

        @media(max-width: 768px) {

            .header {
                padding: 25px;
            }

            .header-content h1 {
                font-size: 25px;
            }

            .content {
                padding: 25px;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .info-cards {
                grid-template-columns: 1fr;
            }

            .ann-icon {
                display: none;
            }
        }

    </style>
</head>

<body>

<div class="container">

    <!-- HEADER -->
    <div class="header">

        <div class="header-content">
            <h1>🧠 ANN Prediction System</h1>
            <p>
                Artificial Neural Network powered prediction application
            </p>
        </div>

        <div class="ann-icon">
            🧠
        </div>

    </div>


    <!-- MAIN CONTENT -->
    <div class="content">

        <div class="info-cards">

            <div class="info-card">
                <h3>MODEL</h3>
                <p>Artificial Neural Network</p>
            </div>

            <div class="info-card">
                <h3>FRAMEWORK</h3>
                <p>TensorFlow / Keras</p>
            </div>

            <div class="info-card">
                <h3>DEPLOYMENT</h3>
                <p>Flask + Render</p>
            </div>

        </div>


        <h2 class="section-title">
            Enter Prediction Details
        </h2>

        <p class="section-description">
            Enter the required values below and click Predict.
        </p>


        <form method="POST">

            <div class="form-grid">

                <!--
                ==================================================
                IMPORTANT:
                Replace these fields with the actual features
                used while training your ANN model.
                ==================================================
                -->

                <div class="input-group">
                    <label>Feature 1</label>
                    <input
                        type="number"
                        step="any"
                        name="feature1"
                        placeholder="Enter Feature 1"
                        required>
                </div>


                <div class="input-group">
                    <label>Feature 2</label>
                    <input
                        type="number"
                        step="any"
                        name="feature2"
                        placeholder="Enter Feature 2"
                        required>
                </div>


                <div class="input-group">
                    <label>Feature 3</label>
                    <input
                        type="number"
                        step="any"
                        name="feature3"
                        placeholder="Enter Feature 3"
                        required>
                </div>


                <div class="input-group">
                    <label>Feature 4</label>
                    <input
                        type="number"
                        step="any"
                        name="feature4"
                        placeholder="Enter Feature 4"
                        required>
                </div>


                <div class="input-group">
                    <label>Feature 5</label>
                    <input
                        type="number"
                        step="any"
                        name="feature5"
                        placeholder="Enter Feature 5"
                        required>
                </div>


                <div class="input-group">
                    <label>Feature 6</label>
                    <input
                        type="number"
                        step="any"
                        name="feature6"
                        placeholder="Enter Feature 6"
                        required>
                </div>

            </div>


            <div class="button-container">

                <button
                    type="submit"
                    class="predict-btn">

                    🔮 Predict Result

                </button>

            </div>

        </form>


        {% if prediction is not none %}

        <div class="result">

            <div class="result-title">
                Prediction Result
            </div>

            <div class="result-value">
                {{ prediction }}
            </div>

        </div>

        {% endif %}


        {% if error %}

        <div class="error">
            ⚠️ {{ error }}
        </div>

        {% endif %}

    </div>


    <div class="footer">
        ANN Prediction System • Built with Python, Flask & TensorFlow
    </div>

</div>

</body>
</html>
"""


# ============================================================
# ROUTE
# ============================================================
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:

            # ------------------------------------------------
            # Get input values
            # ------------------------------------------------
            features = [
                float(request.form["feature1"]),
                float(request.form["feature2"]),
                float(request.form["feature3"]),
                float(request.form["feature4"]),
                float(request.form["feature5"]),
                float(request.form["feature6"])
            ]

            # ------------------------------------------------
            # Convert to NumPy array
            # ------------------------------------------------
            input_data = np.array([features], dtype=np.float32)

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------
            if model is None:
                raise Exception(
                    "ANN model could not be loaded. "
                    + (model_error if not model_loaded else "")
                )

            prediction_result = model.predict(input_data)

            # ------------------------------------------------
            # Handle ANN output
            # ------------------------------------------------
            prediction_array = np.asarray(prediction_result)

            if prediction_array.ndim == 2 and prediction_array.shape[1] == 1:

                probability = float(prediction_array[0][0])

                if probability >= 0.5:
                    prediction = f"Class 1 ({probability:.2%})"
                else:
                    prediction = f"Class 0 ({1 - probability:.2%})"

            elif prediction_array.ndim == 2:

                predicted_class = int(
                    np.argmax(prediction_array[0])
                )

                prediction = f"Class {predicted_class}"

            else:

                prediction = str(prediction_array.flatten()[0])

        except Exception as e:

            error = f"Prediction Error: {str(e)}"


    return render_template_string(
        HTML,
        prediction=prediction,
        error=error
    )


# ============================================================
# HEALTH CHECK
# ============================================================
@app.route("/health")
def health():

    return {
        "status": "running",
        "model_loaded": model_loaded
    }


# ============================================================
# RUN APPLICATION
# ============================================================
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
