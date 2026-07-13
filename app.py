import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(page_title="Course Recommender", layout="centered")
st.title("🎓 Smart Course Recommendation System")
st.write("Type in your skills or interests, and we'll find the best Coursera courses for you!")

# 2. Load Data (Cached so it loads instantly)
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_courses.csv')
    return df

df = load_data()

# 3. Setup TF-IDF Vectorizer
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

# 4. Sidebar Inputs for Filtering
st.sidebar.header("Filter Options")
difficulty_filter = st.sidebar.multiselect(
    "Select Difficulty Levels:",
    options=df['course_difficulty'].unique(),
    default=df['course_difficulty'].unique()
)


# 5. User Input
user_skills = st.text_input("Enter Skills (e.g., Python, Machine Learning, Excel):", "")

# 6. Recommendation Logic
if st.button("Recommend Courses"):
    if user_skills.strip() == "":
        st.warning("Please enter some skills first!")
    else:
        # Vectorize input and calculate similarity
        user_vector = tfidf.transform([user_skills.lower()])
        similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
        
        # Add scores to a temporary copy of dataframe
        results_df = df.copy()
        results_df['similarity'] = similarity_scores
        
        # Filter based on sidebar selection
        results_df = results_df[results_df['course_difficulty'].isin(difficulty_filter)]
        
        # Get top 5 matches
        top_recommendations = results_df.sort_values(by='similarity', ascending=False).head(5)
        
        # Display Results
        st.subheader("📚 Top Recommended Courses For You:")
        
        for index, row in top_recommendations.iterrows():
            with st.container():
                # Format text back to Title Case for better presentation
                title = str(row['course_title']).title()
                org = str(row['course_organization']).title()
                diff = str(row['course_difficulty']).title()
                
                st.markdown(f"### 📘 {title}")
                st.write(f"**Provided by:** {org} | **Difficulty:** {diff}")
                st.write(f"Match Confidence Score: `{round(row['similarity'] * 100, 1)}%`")
                st.markdown("---")