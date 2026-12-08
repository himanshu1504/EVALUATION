import os
import json
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document


# ---------------- Setup ----------------
load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    st.error("GROQ_API_KEY not found. Add it to your .env file.")
    st.stop()

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


# ---------------- Schemas ----------------
class JobD(BaseModel):
    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    minimum_experience: float | None
    education_requirements: list[str]
    responsibilities: list[str]


class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    total_experience_years: float | None = None
    skills: list[str] = []
    experiences: list[Experience] = []
    education: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []


class MatchResult(BaseModel):
    candidate_name: str | None = None
    matching_skills: list[str] = []
    missing_skills: list[str] = []
    experience_requirement_met: bool | None = None
    score: float
    verdict: str
    reasoning: str


# ---------------- LLM helper ----------------
def ask_llm_json(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(response.choices[0].message.content)


def parse_job(job_description):
    system_prompt = f"""
    You are an expert HR assistant.
    Extract structured information from the job description.

    Return ONLY valid JSON matching this schema:
    {JobD.model_json_schema()}

    IMPORTANT:
    Do NOT return the schema itself.
    Do NOT return fields like "properties", "title" or "type".
    If minimum experience is not mentioned, return null.
    If a list has no information, return an empty list.
    Do not invent information.
    """
    data = ask_llm_json(system_prompt, f"Analyze this job description:\n\n{job_description}")
    return JobD(**data)


def parse_resume(resume_text):
    system_prompt = f"""
    You are an expert resume parser.
    Extract information based on meaning, not only exact section headings.
    Internships count as experience. Skills may appear anywhere in the resume.

    Return ONLY valid JSON matching this schema:
    {Resume.model_json_schema()}

    IMPORTANT:
    Do NOT return the schema itself.
    Do not invent information.
    If a value is missing, return null. If a list is empty, return an empty list.
    """
    data = ask_llm_json(system_prompt, f"Parse this resume:\n\n{resume_text}")
    return Resume(**data)


def final_score(job, resume):
    system_prompt = f"""
    You are an experienced HR recruiter.
    Compare the candidate's resume with the job description.

    Scoring rules:
    - score is a match percentage from 0 to 100.
    - Required skills matter more than preferred skills.
    - Skills used in real work or internships count more than skills only listed.
    - verdict must be exactly one of: "Strong match", "Partial match", "No match".
    - reasoning must be 2-3 short sentences.

    Return ONLY valid JSON matching this schema:
    {MatchResult.model_json_schema()}

    Do NOT return the schema itself. Do not invent information.
    """
    user_prompt = f"""
    JOB DESCRIPTION:
    {job.model_dump_json(indent=2)}

    CANDIDATE RESUME:
    {resume.model_dump_json(indent=2)}
    """
    data = ask_llm_json(system_prompt, user_prompt)
    return MatchResult(**data)


# ---------------- File reading ----------------
def read_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def read_docx(file):
    document = Document(file)
    text = ""
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"
    return text


def read_resume(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".pdf":
        return read_pdf(uploaded_file)
    elif suffix == ".docx":
        return read_docx(uploaded_file)
    return None


# ---------------- UI ----------------
st.set_page_config(page_title="Resume-JD Matcher", page_icon="📄", layout="wide")
st.title("📄 AI Resume-JD Matcher")
st.caption("Paste a job description, upload resumes, and get a score, verdict and reasoning for each candidate.")

job_description = st.text_area("Job description", height=250, placeholder="Paste the full job description here...")

uploaded_files = st.file_uploader(
    "Upload resumes (PDF or Word)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if st.button("Evaluate resumes", type="primary"):
    if not job_description.strip():
        st.warning("Please paste a job description.")
        st.stop()
    if not uploaded_files:
        st.warning("Please upload at least one resume.")
        st.stop()

    with st.spinner("Reading the job description..."):
        job = parse_job(job_description)

    with st.expander("What the AI understood from the job description"):
        st.json(job.model_dump())

    all_results = []
    progress = st.progress(0, text="Starting...")

    for i, uploaded_file in enumerate(uploaded_files):
        progress.progress(i / len(uploaded_files), text=f"Evaluating {uploaded_file.name}...")
        try:
            resume_text = read_resume(uploaded_file)
            if not resume_text or not resume_text.strip():
                st.warning(f"Skipped {uploaded_file.name}: no readable text (maybe a scanned PDF).")
                continue

            parsed_resume = parse_resume(resume_text)   # LLM call 1
            time.sleep(2)
            result = final_score(job, parsed_resume)    # LLM call 2
            time.sleep(2)

            all_results.append({"file": uploaded_file.name, "resume": parsed_resume, "result": result})
        except Exception as e:
            st.error(f"Failed on {uploaded_file.name}: {e}")

    progress.progress(1.0, text="Done!")

    if not all_results:
        st.error("No resumes could be evaluated.")
        st.stop()

    all_results.sort(key=lambda c: c["result"].score, reverse=True)

    # Summary table
    st.subheader("Ranking")
    st.dataframe(
        [
            {
                "Rank": rank,
                "Candidate": c["result"].candidate_name or c["resume"].name or c["file"],
                "Score": c["result"].score,
                "Verdict": c["result"].verdict,
            }
            for rank, c in enumerate(all_results, start=1)
        ],
        hide_index=True,
    )

    # Detail cards
    st.subheader("Details")
    for c in all_results:
        r = c["result"]
        name = r.candidate_name or c["resume"].name or c["file"]
        with st.expander(f"{name} — {r.score:.0f}% — {r.verdict}"):
            st.metric("Match score", f"{r.score:.0f}%")
            st.write(f"**Reasoning:** {r.reasoning}")
            col1, col2 = st.columns(2)
            with col1:
                st.write(" **Matching skills**")
                st.write(", ".join(r.matching_skills) or "None")
            with col2:
                st.write(" **Missing skills**")
                st.write(", ".join(r.missing_skills) or "None")
            met = r.experience_requirement_met
            st.write(f"**Experience requirement met:** {'Yes' if met else 'No' if met is False else 'Not specified'}")
