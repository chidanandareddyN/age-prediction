from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = 'super_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)

# --- User Model ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# --- Load ML model, scaler, and label encoder ---
classifier = pickle.load(open('model/classifier.pkl', 'rb'))
scaler = pickle.load(open('model/scaler.pkl', 'rb'))
label_encoder = pickle.load(open('model/label_encoder.pkl', 'rb'))

# --- Helper function to encode categorical features ---
def encode_category(value):
    try:
        return int(label_encoder.transform([value])[0])
    except:
        return 0  # fallback for unseen category

# --- Routes ---
@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = generate_password_hash(request.form['password'])

        if User.query.filter_by(email=email).first():
            return "User already exists. Try login."

        user = User(email=email, password=password)
        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))

    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session['user'] = user.email
            return redirect(url_for('dashboard'))
        return "Invalid credentials"

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/about')
def about():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('about.html')

@app.route('/FAQ')
def FAQ():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('FAQ.html')

@app.route('/contact')
def contact():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('contact.html')

# --- Home / Age Prediction Page ---
@app.route('/home', methods=['GET', 'POST'])
def home():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        try:
            # --- Numeric features (12 features for scaler) ---
            numeric_features = [
                'Height','Weight','Cholesterol','BMI','Blood_Glucose',
                'Bone_Density','Vision','Hearing','Physical_Activity',
                'Sleep','Stress','Pollution'
            ]
            X_num = [float(request.form[f]) for f in numeric_features]

            # --- Categorical features (encoded) ---
            categorical_features = [
                'Gender','Smoking','Alcohol','Diet','Chronic_Diseases','Medication',
                'Family_History','Cognitive_Function','Mental_Health',
                'Education','Income','Sun_Exposure'
            ]
            X_cat = [encode_category(request.form[f]) for f in categorical_features]

            # --- Combine numeric + categorical ---
            X = np.array([X_num + X_cat])

            # --- Scale numeric features only ---
            X[:, :len(numeric_features)] = scaler.transform(X[:, :len(numeric_features)])

            # --- Predict age ---
            prediction = classifier.predict(X)[0]

            # --- Fix negative / float predictions ---
            predicted_age = int(abs(round(float(prediction))))

            result = f"Predicted Age: {predicted_age} years"

            return render_template('result.html', prediction=result)

        except Exception as e:
            return f"Error: {str(e)}"

    return render_template('home.html')

# --- Main ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, host="0.0.0.0", port=5003)
