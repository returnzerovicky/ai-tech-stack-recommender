import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# Dataset
# ==========================================

data = {
    "Job Role": [
        "Data Scientist",
        "Backend Developer",
        "Frontend Developer",
        "Machine Learning Engineer",
        "DevOps Engineer",
        "Cyber Security Analyst",
        "Cloud Engineer",
        "AI Engineer"
    ],

    "Skills": [
        "python machine learning pandas numpy sql data analysis statistics",
        "python java sql api django flask backend",
        "html css javascript react bootstrap ui frontend",
        "python tensorflow pytorch machine learning deep learning",
        "docker kubernetes aws linux ci cd git",
        "network security ethical hacking kali linux cybersecurity",
        "aws azure docker kubernetes cloud linux",
        "python llm langchain rag vector database prompt engineering"
    ]
}

df = pd.DataFrame(data)

# ==========================================
# Display Available Skills
# ==========================================

print("=" * 60)
print("        AI TECH STACK RECOMMENDER")
print("=" * 60)

print("\nAvailable Domains:\n")

for i, role in enumerate(df["Job Role"], start=1):
    print(f"{i}. {role}")

print("\nEnter your skills/interests")
print("Example:")
print("python machine learning sql")
print()

# ==========================================
# User Input
# ==========================================

user_input = input("Your Skills: ")

# ==========================================
# TF-IDF Vectorization
# ==========================================

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(df["Skills"])

user_vector = vectorizer.transform([user_input])

# ==========================================
# Cosine Similarity
# ==========================================

similarity = cosine_similarity(user_vector, tfidf_matrix)

df["Similarity Score"] = similarity.flatten()

# ==========================================
# Sort Recommendations
# ==========================================

recommendations = df.sort_values(
    by="Similarity Score",
    ascending=False
)

# ==========================================
# Display Top Recommendations
# ==========================================

print("\n" + "=" * 60)
print("TOP RECOMMENDATIONS")
print("=" * 60)

top = recommendations.head(3)

for index, row in top.iterrows():

    print(f"\nJob Role : {row['Job Role']}")
    print(f"Matching Skills : {row['Skills']}")
    print(f"Similarity Score : {row['Similarity Score']:.2f}")

print("\nThank you for using AI Recommendation System!")