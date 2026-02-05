from flask import Flask, render_template, request
import pandas as pd
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")

data = pd.read_csv(CSV_PATH)

X = data[['attendance', 'internal_marks', 'assignment_score', 'previous_gpa']]
y = data['final_result']

# Dataset averages (for comparison chart)
avg_attendance = round(X['attendance'].mean(), 2)
avg_internal = round(X['internal_marks'].mean(), 2)
avg_assignment = round(X['assignment_score'].mean(), 2)
avg_gpa = round(X['previous_gpa'].mean(), 2)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

# Model accuracy
y_pred = model.predict(X_scaled)
model_accuracy = round(accuracy_score(y, y_pred) * 100, 2)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    attendance = float(request.form["attendance"])
    internal = float(request.form["internal"])
    assignment = float(request.form["assignment"])
    gpa = float(request.form["gpa"])

    input_data = scaler.transform([[attendance, internal, assignment, gpa]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    percentage = round(probability * 100)

    result = "PASS ✅" if prediction == 1 else "FAIL ❌"

    return render_template(
        "result.html",
        result=result,
        percentage=percentage,
        attendance=attendance,
        internal=internal,
        assignment=assignment,
        gpa=gpa,
        avg_attendance=avg_attendance,
        avg_internal=avg_internal,
        avg_assignment=avg_assignment,
        avg_gpa=avg_gpa,
        accuracy=model_accuracy
    )

if __name__ == "__main__":
    app.run(debug=True)
