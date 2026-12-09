import os

import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="AI Resume Assistant", page_icon="📄", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Sora', sans-serif; }
.stApp { background: #F4F6FB; color: #1B1F3B; color-scheme: light; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
.stApp li, .stApp span, .stApp [data-testid="stMarkdownContainer"] { color: #1B1F3B; }
header[data-testid="stHeader"] { background: transparent; }
.stTextArea textarea, .stTextInput input, div[data-baseweb="select"] > div {
    background: #fff !important; color: #1B1F3B !important; border-color: #DCE1F2 !important;
}
.hero h1, .hero p { color: #fff !important; }
.hero p { color: #D9E2FF !important; }
.block-container { padding-top: 1.6rem; max-width: 1150px; }

/* hero */
.hero {
    background: linear-gradient(120deg, #1E1B4B 0%, #4338CA 55%, #0D9488 100%);
    border-radius: 22px; padding: 2.4rem 2.6rem; margin-bottom: 1.6rem;
    color: #fff; box-shadow: 0 18px 40px rgba(67, 56, 202, .25);
}
.hero h1 { margin: 0 0 .4rem 0; font-size: 2.3rem; font-weight: 700; letter-spacing: -.02em; color: #fff; }
.hero p { margin: 0; font-size: 1.02rem; color: #D9E2FF; max-width: 640px; line-height: 1.6; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: .5rem; border-bottom: none; }
.stTabs [data-baseweb="tab"] {
    background: #fff; border-radius: 999px; padding: .5rem 1.2rem;
    border: 1px solid #DCE1F2; font-weight: 600; color: #3B3F68;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #4F46E5, #0EA5A4); color: #fff !important; border-color: transparent;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #4F46E5, #0EA5A4); color: #fff; border: none;
    border-radius: 12px; padding: .6rem 1.4rem; font-weight: 600;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 10px 22px rgba(79, 70, 229, .3); color: #fff;
}

/* inputs + result card */
.stTextArea textarea, .stTextInput input { border-radius: 12px; }
section[data-testid="stSidebar"] { background: #EAEDF8; }
.result-card {
    background: #fff; border: 1px solid #DCE1F2; border-radius: 18px;
    padding: 1.2rem 1.5rem; margin-top: 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>AI Resume Assistant</h1>
  <p>Upload your resume, get honest feedback, tailor it to a job post, and draft a cover letter in seconds.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- helpers
FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
SKIP = ("whisper", "orpheus", "guard", "tts", "compound", "embed")


@st.cache_data(ttl=3600, show_spinner=False)
def available_models(key: str) -> list:
    """Ask Groq which chat models this key can use, so the list never goes stale."""
    try:
        ids = [m.id for m in Groq(api_key=key).models.list().data]
        ids = [i for i in ids if not any(w in i for w in SKIP)]
        ids.sort(key=lambda i: (not i.startswith("openai/gpt-oss"), i))
        return ids or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS

SYSTEM_PROMPT = (
    "You are an expert career coach and professional resume writer. "
    "Be specific, honest and practical. Never invent experience, employers, degrees or numbers: "
    "when a metric is missing, use a placeholder such as [X%]. Format answers in clean Markdown."
)


def get_api_key() -> str:
    """Key priority: Streamlit secrets -> environment variable -> sidebar input."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def read_resume(uploaded) -> str:
    if uploaded is None:
        return ""
    if uploaded.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded)
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    return uploaded.read().decode("utf-8", errors="ignore").strip()


def stream_answer(client: Groq, model: str, temperature: float, prompt: str):
    stream = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=4096,
        stream=True,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    for chunk in stream:
        yield chunk.choices[0].delta.content or ""


def run(key: str, prompt: str, download_name: str):
    """Stream the model's answer into a card and offer it as a download."""
    if not api_key:
        st.error("Add your Groq API key in the sidebar first.")
        return
    client = Groq(api_key=api_key)
    try:
        with st.container():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            text = st.write_stream(stream_answer(client, model, creativity, prompt))
            st.markdown("</div>", unsafe_allow_html=True)
        st.session_state[key] = text
    except Exception as e:
        st.error(f"Groq request failed: {e}")
        return
    st.download_button("Download as .md", text, file_name=download_name, key=f"dl_{key}")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    api_key = get_api_key() or st.text_input(
        "Groq API key", type="password", help="Get a free key at console.groq.com"
    )
    model = st.selectbox("Model", available_models(api_key) if api_key else FALLBACK_MODELS)
    creativity = st.slider("Creativity", 0.0, 1.0, 0.4, 0.1)

    st.divider()
    st.header("Your resume")
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    pasted = st.text_area("…or paste the text", height=180)

resume_text = (read_resume(uploaded) or pasted.strip())[:12000]

if resume_text:
    st.sidebar.success(f"Resume loaded ({len(resume_text.split())} words)")
else:
    st.info("Upload or paste your resume in the sidebar to get started.")

# ---------------------------------------------------------------- tabs
tab_review, tab_tailor, tab_letter, tab_bullets = st.tabs(
    ["Review", "Tailor to a job", "Cover letter", "Rewrite bullets"]
)

with tab_review:
    st.subheader("Resume review")
    target_role = st.text_input("Target role (optional)", placeholder="e.g. Junior Data Analyst")
    if st.button("Review my resume", disabled=not resume_text):
        run(
            "review",
            f"Review this resume{f' for a {target_role} role' if target_role else ''}.\n"
            "Give: 1) an ATS-friendliness score out of 100 with a short reason, 2) top strengths, "
            "3) weaknesses, 4) the 5 most valuable fixes in priority order, 5) formatting and wording issues.\n\n"
            f"RESUME:\n{resume_text}",
            "resume_review.md",
        )

with tab_tailor:
    st.subheader("Tailor your resume to a job post")
    job_desc = st.text_area("Paste the job description", height=220)
    if st.button("Tailor my resume", disabled=not (resume_text and job_desc.strip())):
        run(
            "tailor",
            "Compare the resume with the job description. Give: 1) a match score out of 100, "
            "2) keywords and skills from the job post that are missing, 3) a rewritten professional summary, "
            "4) 5 rewritten bullet points that fit the job, using only facts from the resume, "
            "5) skills to add only if the candidate genuinely has them.\n\n"
            f"JOB DESCRIPTION:\n{job_desc[:6000]}\n\nRESUME:\n{resume_text}",
            "tailored_resume.md",
        )

with tab_letter:
    st.subheader("Cover letter")
    c1, c2, c3 = st.columns(3)
    company = c1.text_input("Company")
    role = c2.text_input("Role")
    tone = c3.selectbox("Tone", ["Professional", "Friendly", "Confident", "Concise"])
    letter_jd = st.text_area("Job description (optional)", height=140, key="letter_jd")
    if st.button("Write cover letter", disabled=not (resume_text and company and role)):
        run(
            "letter",
            f"Write a {tone.lower()} cover letter of about 250 words for the {role} role at {company}. "
            "Use only facts from the resume, open with something specific, and end with a clear call to action.\n\n"
            f"JOB DESCRIPTION:\n{letter_jd[:6000] or 'Not provided'}\n\nRESUME:\n{resume_text}",
            "cover_letter.md",
        )

with tab_bullets:
    st.subheader("Rewrite weak bullet points")
    bullets = st.text_area(
        "Paste bullet points, one per line",
        height=180,
        placeholder="Worked on the company website\nHelped customers with problems",
    )
    if st.button("Make them stronger", disabled=not bullets.strip()):
        run(
            "bullets",
            "Rewrite each bullet using a strong action verb, the tool or method used, and the result. "
            "Use [X] placeholders for numbers the user has not given. Show the original and the rewrite.\n\n"
            f"BULLETS:\n{bullets[:4000]}",
            "better_bullets.md",
        )
