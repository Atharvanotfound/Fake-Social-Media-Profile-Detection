"""
fake_profile_singlefile_app.py
Single-file Flask app for Fake Profile Detection.

How to use (Windows):
1. Put this file in the same folder as:
   - model.pkl    (optional; if present it will be loaded)
   - combined_fake_profiles.csv   (optional; used to auto-train if model.pkl missing)
2. Install dependencies (Windows):
   pip install flask scikit-learn pandas joblib numpy
3. Run:
   python fake_profile_singlefile_app.py
4. Open in your browser:
   http://127.0.0.1:5000

Behavior:
- If model.pkl exists it will be loaded and used.
- If model.pkl is missing but combined_fake_profiles.csv is present, the app will attempt
  to train a simple classifier automatically and save model.pkl for future runs.
- If neither is present, the app falls back to a tiny heuristic "fake score" function
  (so the app still runs).
- The HTML form expects the features:
    followers, following, posts, bio_length, profile_pic (0/1), verified (0/1)
  These match the fields in your uploaded index.html.
"""

import os
import io
import traceback
from flask import Flask, request, render_template_string, redirect, url_for
import numpy as np

# Try imports that might not be installed; give nice error if missing.
try:
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
except Exception as e:
    missing = e
    # We'll still allow the app to run if we fall back to heuristic mode below.
    joblib = None
    pd = None
    RandomForestClassifier = None
    StandardScaler = None
    Pipeline = None

APP_PORT = 5000
MODEL_FILENAME = "model.pkl"
CSV_FILENAME = "combined_fake_profiles.csv"

# Embedded HTML template (based on your index.html, slightly adapted)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Fake Profile Detector</title>
  <style>
    body { font-family: Arial, Helvetica, sans-serif; background: #f4f4f4; padding: 20px; }
    .container { background: white; padding: 30px; border-radius: 10px; width: 420px; margin: auto; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
    h2 { text-align: center; margin: 0 0 12px 0; }
    input { width: 100%; padding: 8px; margin: 8px 0; box-sizing: border-box; border-radius:6px; border:1px solid #ccc; }
    .row { display:flex; gap:8px; }
    .half { width: 50%; }
    .controls { display:flex; gap:8px; margin-top:8px; }
    button { background: teal; color: white; border: none; padding: 10px; cursor: pointer; flex:1; border-radius:6px; font-weight:600; }
    button.secondary { background: #888; }
    button:hover { opacity: 0.95; }
    .result { text-align:center; font-size:1.05em; margin-top:12px; }

    /* card styles */
    .result-card { padding:12px; border-radius:8px; margin-top:12px; text-align:center; color:white; font-weight:700; }
    .risk-low { background: linear-gradient(90deg,#21c07a,#28a745); }       /* green */
    .risk-medium { background: linear-gradient(90deg,#ffd54f,#ffc107); color:#111; } /* yellow */
    .risk-high { background: linear-gradient(90deg,#ff6b6b,#dc3545); }     /* red */
    .meta { margin-top:6px; font-weight:600; color:rgba(255,255,255,0.95); font-size:0.9rem; }
    .proba { margin-top:8px; font-size:0.95rem; color:#222; font-weight:600; }
    .helper { text-align:center; margin-top:12px; color:#666; font-size:0.95rem; }
    .small { font-size:0.85rem; color:#555; margin-top:8px; text-align:center; }
    .error { color: #b00020; font-weight:700; text-align:center; margin-top:10px; }
  </style>
</head>
<body>
  <div class="container">
    <h2>Fake Profile Detection</h2>

    <form id="profile-form" action="/predict" method="post" autocomplete="off">
      <input type="number" name="followers" placeholder="Followers" required value="{{ values.followers }}">
      <input type="number" name="following" placeholder="Following" required value="{{ values.following }}">
      <input type="number" name="posts" placeholder="Posts" required value="{{ values.posts }}">
      <input type="number" name="bio_length" placeholder="Bio Length" required value="{{ values.bio_length }}">
      <div class="row">
        <input class="half" type="number" name="profile_pic" placeholder="Profile Pic (1=Yes,0=No)" required min="0" max="1" value="{{ values.profile_pic }}">
        <input class="half" type="number" name="verified" placeholder="Verified (1=Yes,0=No)" required min="0" max="1" value="{{ values.verified }}">
      </div>

      <div class="controls">
        <button type="submit">Predict</button>
        <button type="button" class="secondary" id="clear-btn">Reset</button>
      </div>
    </form>

    <div class="result">
      {% if error %}
        <div class="error">Error: {{ error }}</div>
      {% elif result %}
        {% set cls = 'risk-low' if risk == 'Low' else ('risk-medium' if risk == 'Medium' else 'risk-high') %}
        <div class="result-card {{ cls }}">
          Profile: {{ result }} — Risk: {{ risk }}
          <div class="meta">Confidence: {{ confidence }}</div>
        </div>

        {% if proba %}
          <div class="proba">
            P(Fake): {{ '%.2f' % proba }}
          </div>
        {% endif %}
      {% else %}
        <span class="helper">Enter features and click Predict.</span>
      {% endif %}
    </div>

    <div class="small">
      Model: <strong>{{ model_info }}</strong><br>
      (This single-file app will try to auto-train if model.pkl is missing and CSV is available.)
    </div>
  </div>

  <script>
    document.getElementById('clear-btn').addEventListener('click', function () {
      const form = document.getElementById('profile-form');
      form.querySelectorAll('input').forEach(i => i.value = '');
      const resultArea = document.querySelector('.result');
      if (resultArea) resultArea.innerHTML = '<span class="helper">Enter features and click Predict.</span>';
    });
  </script>
</body>
</html>
"""

# Global placeholders for model/scaler/features so predict endpoint can use them
MODEL = None
SCALER = None
FEATURES = ['followers', 'following', 'posts', 'bio_length', 'profile_pic', 'verified']
MODEL_INFO = "No model loaded (heuristic mode)"

app = Flask(__name__)


def load_model_if_exists():
    global MODEL, SCALER, FEATURES, MODEL_INFO
    if joblib is None:
        print("joblib/pandas/sklearn not available — app will run in heuristic fallback mode.")
        MODEL_INFO = "Heuristic fallback (libraries missing)"
        return False

    if os.path.exists(MODEL_FILENAME):
        try:
            obj = joblib.load(MODEL_FILENAME)
            # support either a pipeline or dict like {'model':..., 'scaler':..., 'features':...}
            if isinstance(obj, dict):
                MODEL = obj.get('model')
                SCALER = obj.get('scaler')
                FEATURES = obj.get('features', FEATURES)
                MODEL_INFO = f"Loaded dict model from {MODEL_FILENAME}"
            else:
                # if it's a pipeline, use it directly (we'll assume it accepts raw X)
                MODEL = obj
                SCALER = None
                MODEL_INFO = f"Loaded model from {MODEL_FILENAME}"
            print("Loaded model from", MODEL_FILENAME)
            return True
        except Exception as e:
            print("Failed to load model.pkl:", e)
            MODEL_INFO = f"Failed to load model.pkl: {e}"
            return False
    else:
        print("No model.pkl found.")
        return False


def try_train_model_from_csv():
    """
    Attempt to train a small model using combined_fake_profiles.csv.
    The CSV may have different column names; attempt to detect label column.
    Trained model is saved as model.pkl (dict with keys model, scaler, features).
    """
    global MODEL, SCALER, FEATURES, MODEL_INFO

    if pd is None:
        print("pandas not installed — can't train from CSV.")
        MODEL_INFO = "Heuristic fallback (pandas missing)"
        return False

    if not os.path.exists(CSV_FILENAME):
        print("CSV not found:", CSV_FILENAME)
        return False

    try:
        df = pd.read_csv(CSV_FILENAME)
        print("CSV loaded, shape:", df.shape)
    except Exception as e:
        print("Error reading CSV:", e)
        MODEL_INFO = f"CSV read error: {e}"
        return False

    # Common candidate label names
    label_candidates = ['label', 'is_fake', 'isFake', 'fake', 'target', 'y']
    label_col = None
    for c in label_candidates:
        if c in df.columns:
            label_col = c
            break

    # If not found, try to find any binary column (0/1)
    if label_col is None:
        # try to find a column with only 0 and 1 (or two unique values)
        for c in df.columns:
            if df[c].dropna().nunique() == 2:
                label_col = c
                print("Auto-detected label column:", c)
                break

    if label_col is None:
        print("Could not find a label column in CSV. Available columns:", df.columns.tolist())
        MODEL_INFO = "CSV present but no label column detected"
        return False

    # Candidate feature columns we prefer
    pref_features = ['followers', 'following', 'posts', 'bio_length', 'profile_pic', 'verified']
    # Build feature list by intersection; if missing prefer numeric columns
    features = [c for c in pref_features if c in df.columns]
    if len(features) < 3:
        # add numeric columns until we have at least 3 features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != label_col and c not in features]
        # append up to 6 total
        for c in numeric_cols:
            features.append(c)
            if len(features) >= 6:
                break

    if len(features) == 0:
        print("No numeric features found to train model.")
        MODEL_INFO = "CSV present but no usable feature columns"
        return False

    # Prepare X and y
    df_clean = df[features + [label_col]].dropna()
    X = df_clean[features].values
    y = df_clean[label_col].values

    # Try to coerce labels to binary 0/1 if possible
    # If labels are strings like 'fake'/'genuine', map them
    if y.dtype == object or y.dtype.kind in ('U', 'S'):
        unique = list(pd.Series(y).unique())
        if len(unique) == 2:
            mapping = {unique[0]: 0, unique[1]: 1}
            try:
                y_mapped = pd.Series(y).map(mapping).astype(int).values
                y = y_mapped
            except Exception:
                # fallback: try to label by comparing to strings 'fake'
                y = np.array([1 if str(v).lower().find('fake') >= 0 else 0 for v in y], dtype=int)
        else:
            # fallback numeric conversion
            try:
                y = y.astype(int)
            except Exception:
                y = np.array([1 if str(v).lower().find('fake') >= 0 else 0 for v in y], dtype=int)
    else:
        # numeric; ensure 0/1 mapping if values are not 0/1
        unique_vals = np.unique(y)
        if set(unique_vals.tolist()) != {0, 1} and len(unique_vals) == 2:
            # map the smaller to 0, larger to 1
            sorted_vals = sorted(unique_vals.tolist())
            mapping = {sorted_vals[0]: 0, sorted_vals[1]: 1}
            y = np.array([mapping[v] for v in y], dtype=int)

    # Train/test split and small RandomForest pipeline
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y if len(np.unique(y)) > 1 else None)
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        score = pipeline.score(X_test, y_test) if len(np.unique(y)) > 1 else None

        # Save model as dict so we retain feature order and scaler separately
        MODEL = pipeline
        SCALER = None  # pipeline encapsulates scaler
        FEATURES = features
        MODEL_INFO = f"Trained RandomForest on CSV (features: {features}; val_score: {score:.3f})" if score is not None else f"Trained RandomForest on CSV (features: {features})"

        # Persist to model.pkl
        try:
            joblib.dump({'model': MODEL, 'features': FEATURES}, MODEL_FILENAME)
            print("Saved trained model to", MODEL_FILENAME)
        except Exception as e:
            print("Warning: unable to save model.pkl:", e)

        return True
    except Exception as e:
        print("Training failed:", e)
        traceback.print_exc()
        MODEL_INFO = f"Training failed: {e}"
        return False


def heuristic_score(followers, following, posts, bio_length, profile_pic, verified):
    """
    Tiny heuristic that returns a probability-like score in [0,1] for "fake".
    This is used only if sklearn/joblib are unavailable or no trained model exists.
    Rules (simple):
      - Very low followers relative to following -> suspicious
      - Very low posts -> suspicious
      - Very short bio -> suspicious
      - No profile_pic -> suspicious
      - Not verified -> slightly suspicious
    This is not ML; it's just a fallback so the UI remains functional.
    """
    score = 0.0
    # normalize-ish contributions
    try:
        if followers < 50 and following > 100:
            score += 0.35
        if posts < 5:
            score += 0.25
        if bio_length < 20:
            score += 0.15
        if profile_pic == 0:
            score += 0.15
        if verified == 0:
            score += 0.05
    except Exception:
        score = 0.5
    return min(max(score, 0.0), 1.0)


# Initialize model on startup
_loaded = load_model_if_exists()
if not _loaded:
    trained = try_train_model_from_csv()
    if not trained:
        print("Proceeding with heuristic fallback model.")
        if not MODEL_INFO:
            MODEL_INFO = "Heuristic fallback (no trained model)"


@app.route("/", methods=['GET'])
def home():
    defaults = {'followers': '', 'following': '', 'posts': '', 'bio_length': '', 'profile_pic': '0', 'verified': '0'}
    return render_template_string(HTML_TEMPLATE,
                                  values=defaults,
                                  result=None,
                                  error=None,
                                  proba=None,
                                  model_info=MODEL_INFO)


@app.route("/predict", methods=['POST'])
def predict():
    error_msg = None
    try:
        # read inputs safely
        def rfloat(name, default=0.0):
            v = request.form.get(name, "")
            if v == "":
                return default
            try:
                return float(v)
            except:
                return default

        followers = rfloat('followers', 0.0)
        following = rfloat('following', 0.0)
        posts = rfloat('posts', 0.0)
        bio_length = rfloat('bio_length', 0.0)
        profile_pic = int(rfloat('profile_pic', 0))
        verified = int(rfloat('verified', 0))

        X = np.array([[followers, following, posts, bio_length, profile_pic, verified]], dtype=float)

        # If we have an sklearn pipeline or model with predict_proba -> use it
        proba_fake = None
        label_text = "Unknown"
        risk_text = "Unknown"

        if MODEL is not None and joblib is not None:
            try:
                # If the model is a pipeline/estimator supporting predict_proba
                if hasattr(MODEL, "predict_proba"):
                    # We must ensure input columns match expected features. If FEATURES differ, try to reorder.
                    if isinstance(FEATURES, (list, tuple)) and FEATURES != ['followers','following','posts','bio_length','profile_pic','verified']:
                        # Attempt to build X based on FEATURES by extracting from request or using 0
                        vals_map = {
                            'followers': followers,
                            'following': following,
                            'posts': posts,
                            'bio_length': bio_length,
                            'profile_pic': profile_pic,
                            'verified': verified
                        }
                        X2 = []
                        for f in FEATURES:
                            X2.append(float(vals_map.get(f, 0.0)))
                        X_use = np.array([X2], dtype=float)
                    else:
                        X_use = X
                    proba_arr = MODEL.predict_proba(X_use)[0]
                    # We assume class 1 corresponds to "fake". If not, we will treat the second column as fake prob.
                    if len(proba_arr) == 2:
                        proba_fake = float(proba_arr[1])
                    else:
                        # If multiclass or odd mapping, take max-prob index as "fake" proxy
                        proba_fake = float(np.max(proba_arr))
                else:
                    # fallback: predict() gives 0/1 or numeric; convert to probability-like
                    pred = MODEL.predict(X)[0]
                    proba_fake = float(pred)
            except Exception as e:
                print("Model prediction error, will fallback to heuristic. Error:", e)
                proba_fake = None

        if proba_fake is None:
            # heuristic if model not available or failed
            proba_fake = heuristic_score(followers, following, posts, bio_length, profile_pic, verified)
            MODEL_LABEL = "Heuristic"
        else:
            MODEL_LABEL = "Sklearn model"

        # Interpret probability into labels
        if proba_fake >= 0.80:
            label_text = "Fake"
            risk_text = "High"
        elif proba_fake >= 0.65:
            label_text = "Fake"
            risk_text = "Medium"
        elif proba_fake >= 0.45:
            label_text = "Uncertain"
            risk_text = "Low"
        else:
            label_text = "Genuine"
            risk_text = "Low"

        values = {
            'followers': followers,
            'following': following,
            'posts': posts,
            'bio_length': bio_length,
            'profile_pic': profile_pic,
            'verified': verified
        }

        return render_template_string(HTML_TEMPLATE,
                                      values=values,
                                      result=label_text,
                                      risk=risk_text,
                                      confidence=f"{proba_fake:.2f}",
                                      proba=proba_fake,
                                      error=None,
                                      model_info=MODEL_INFO if MODEL_INFO else MODEL_LABEL)
    except Exception as e:
        error_msg = f"{e}"
        traceback.print_exc()
        defaults = {'followers': '', 'following': '', 'posts': '', 'bio_length': '', 'profile_pic': '0', 'verified': '0'}
        return render_template_string(HTML_TEMPLATE,
                                      values=defaults,
                                      result=None,
                                      proba=None,
                                      error=error_msg,
                                      model_info=MODEL_INFO)


if __name__ == "__main__":
    # On Windows, debug True is OK during development. The user said they want Windows-specific instructions.
    print("Starting Fake Profile Detector (single-file).")
    print("Model info:", MODEL_INFO)
    app.run(host="127.0.0.1", port=APP_PORT, debug=True)
