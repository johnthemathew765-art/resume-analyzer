from io import BytesIO

import streamlit as st
from analyzer import extract_text, analyze

# Cache results so repeat runs on the same input are not recomputed.
# Entries stay in memory only, for at most an hour.
CACHE = dict(max_entries=20, ttl=3600, show_spinner=False)

@st.cache_data(**CACHE)
def read_resume(data, name):
    return extract_text(BytesIO(data), name)

run_analysis = st.cache_data(**CACHE)(analyze)

st.title("AI Resume Analyzer")
file = st.file_uploader("Resume (PDF or DOCX)", type=["pdf","docx"])
jd = st.text_area("Job description", height=200)

if st.button("Analyze"):
    if not file or not jd.strip():
        st.warning("Upload a resume and paste a job description.")
    else:
        try:
            with st.spinner("Analyzing..."):
                r = run_analysis(read_resume(file.getvalue(), file.name), jd)
        except Exception as e:
            st.error(f"Could not analyze: {e}")
        else:
            st.metric("Match score", f"{r['score']}%")
            st.progress(min(int(r["score"]), 100))
            st.write(f"Text similarity: {r['similarity']}%")
            if r["coverage"] is None:
                st.info("No known skills found in the job description; score uses text similarity only.")
            else:
                st.write(f"Skill coverage: {r['coverage']}%")
            st.subheader("Matched skills")
            st.write(", ".join(r["matched"]) or "None")
            st.subheader("Missing skills")
            st.write(", ".join(r["missing"]) or "None")
            st.subheader("Suggestions")
            for t in r["tips"] or ["No major issues found."]:
                st.write("- " + t)
