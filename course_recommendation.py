import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 10 technical courses
courses = [
    {"name": "Python Programming", "description": "Learn Python programming, variables, loops, functions, data structures and problem solving."},
    {"name": "Data Science", "description": "Learn data analysis, statistics, data visualization, Python and extracting insights from data."},
    {"name": "Machine Learning", "description": "Study machine learning algorithms, model training, prediction, classification and Python."},
    {"name": "Web Development", "description": "Build websites using HTML, CSS, JavaScript, frontend development and backend basics."},
    {"name": "Artificial Intelligence", "description": "Explore artificial intelligence, intelligent systems, neural networks, automation and AI applications."},
    {"name": "Cyber Security", "description": "Learn network security, ethical hacking, cyber attacks, digital safety and information protection."},
    {"name": "Cloud Computing", "description": "Understand cloud services, virtual machines, cloud storage, deployment and scalable applications."},
    {"name": "Android App Development", "description": "Create mobile applications, Android apps, user interfaces and app development projects."},
    {"name": "Database Management", "description": "Learn SQL, database design, tables, queries, data storage and database management systems."},
    {"name": "Digital Marketing", "description": "Learn SEO, social media marketing, online advertising, content strategy and website promotion."},
]

@st.cache_resource
def build_course_vectors():
    course_texts = [
        course["name"] + " " + course["description"] for course in courses
    ]
    vectorizer = TfidfVectorizer(stop_words="english")
    course_vectors = vectorizer.fit_transform(course_texts)
    return vectorizer, course_vectors

def recommend_courses(user_query, vectorizer, course_vectors, top_n=3):
    query_vector = vectorizer.transform([user_query])
    scores = cosine_similarity(query_vector, course_vectors).flatten()
    ranked_indexes = scores.argsort()[::-1][:top_n]
    return [(courses[i], scores[i]) for i in ranked_indexes], scores

# Page configuration
st.set_page_config(
    page_title="College Course Recommendation System",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 College Course Recommendation System")
st.caption("NLP | TF-IDF Vectorization | Cosine Similarity")
st.write(
    "Enter your interests or learning goals. The system will compare your text "
    "with the course catalogue and recommend the top 3 matching courses."
)

vectorizer, course_vectors = build_course_vectors()

col1, col2 = st.columns(2)
col1.metric("Courses in catalogue", len(courses))
col2.metric("TF-IDF vocabulary size", len(vectorizer.get_feature_names_out()))

st.subheader("Find your recommended courses")
user_query = st.text_area(
    "What do you want to learn?",
    placeholder="Example: I want to learn Python, data analysis and AI.",
    height=100
)

if st.button("Recommend Courses", type="primary", use_container_width=True):
    if not user_query.strip():
        st.warning("Please enter your interests first.")
    else:
        recommendations, scores = recommend_courses(
            user_query.strip(), vectorizer, course_vectors
        )

        if scores.max() == 0:
            st.warning(
                "No matching course terms were found. Try keywords such as "
                "Python, AI, web development, database or marketing."
            )
        else:
            st.success("Here are your top 3 course recommendations:")
            for rank, (course, score) in enumerate(recommendations, start=1):
                with st.container(border=True):
                    st.subheader(f"{rank}. {course['name']}")
                    st.progress(float(score))
                    st.write(f"**Similarity Score:** {score:.4f} ({score * 100:.2f}%)")
                    st.write(course["description"])

            st.info(
                "Note: Similarity scores show text similarity, not a guarantee "
                "of course quality or personal suitability."
            )

with st.expander("View all courses in the catalogue"):
    for course in courses:
        st.markdown(f"**{course['name']}**")
        st.write(course["description"])

st.divider()
st.caption("Project developed using Python, Scikit-learn and Streamlit.")
