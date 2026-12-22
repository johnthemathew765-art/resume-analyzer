import re
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Extend this list to suit your domain
SKILLS = ["python","java","c++","javascript","typescript","html","css","react","angular","node.js",
"django","flask","sql","mysql","postgresql","mongodb","git","docker","kubernetes","aws","azure","linux",
"machine learning","deep learning","nlp","tensorflow","pytorch","scikit-learn","pandas","numpy",
"data analysis","power bi","tableau","excel","rest api","communication","teamwork","leadership"]
SECTIONS = ["education","experience","skills","projects"]

# Compiled once at startup instead of on every analysis
SKILL_PATTERNS = {s: re.compile(r"(?<![a-z0-9+])" + re.escape(s) + r"(?![a-z0-9+])") for s in SKILLS}
NUMBERS = re.compile(r"\d+\s*%|\d+\+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")

def extract_text(file, name):
    name = name.lower()
    if name.endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(file).pages)
    if name.endswith(".docx"):
        d = Document(file)
        cells = [c.text for t in d.tables for r in t.rows for c in r.cells]
        return "\n".join([p.text for p in d.paragraphs] + cells)
    raise ValueError("Upload a PDF or DOCX file")

def find_skills(text):
    t = text.lower()
    # The plain substring check is cheap and skips most regex searches
    return {s for s, p in SKILL_PATTERNS.items() if s in t and p.search(t)}

def analyze(resume, jd):
    if not resume.strip() or not jd.strip():
        raise ValueError("Resume or job description has no readable text")
    m = TfidfVectorizer(stop_words="english", ngram_range=(1,2)).fit_transform([resume, jd])
    similarity = float(cosine_similarity(m[0], m[1])[0,0]) * 100
    need, have = find_skills(jd), find_skills(resume)
    matched, missing = sorted(need & have), sorted(need - have)
    coverage = 100 * len(matched) / len(need) if need else None
    score = similarity if coverage is None else 0.7 * coverage + 0.3 * similarity
    lower = resume.lower()
    absent = [s for s in SECTIONS if s not in lower]
    tips = []
    if missing: tips.append("Add these skills only if you really have them: " + ", ".join(missing))
    if absent: tips.append("Add these sections: " + ", ".join(absent))
    if not NUMBERS.search(resume): tips.append("Quantify achievements, e.g. 'cut load time by 30%'")
    if not EMAIL.search(resume): tips.append("Add an email address")
    return {"score": round(score,1), "similarity": round(similarity,1),
            "coverage": None if coverage is None else round(coverage,1),
            "matched": matched, "missing": missing, "tips": tips}
