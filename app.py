from flask import Flask, render_template, request
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load saved model files
tfidf = pickle.load(open("tfidf.pkl", "rb"))
tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))
drug_names = pickle.load(open("drug_names.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    disease = request.form["disease"]

    # Convert input disease to vector
    user_vec = tfidf.transform([disease])

    # Calculate cosine similarity with all drugs
    similarity = cosine_similarity(user_vec, tfidf_matrix).flatten()

    # Top 10 drugs ranked
    top_indices = similarity.argsort()[::-1][:10]

    results = []
    for i in top_indices:
        results.append({
            "drug": drug_names[i],
            "score": round(similarity[i] * 100, 2)
        })

    return render_template("result.html", results=results, disease=disease)

if __name__ == "__main__":
    app.run(debug=True)
