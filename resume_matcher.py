import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


DATA_DIR = "data"
RESUME_DIR = os.path.join(DATA_DIR, "resumes")
JD_DIR = os.path.join(DATA_DIR, "job_descriptions")


@dataclass
class Document:
    name: str
    text: str


def extract_text_from_pdf(path: str) -> str:
    if PdfReader is None:
        raise ImportError(
            "pypdf is not installed. Install it with 'pip install pypdf' to read PDFs."
        )
    reader = PdfReader(path)
    texts: List[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(texts)


def extract_text_from_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    raise ValueError(f"Unsupported file type for {path}. Use .txt or .pdf.")


def basic_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_documents(directory: str) -> List[Document]:
    docs: List[Document] = []
    if not os.path.isdir(directory):
        return docs

    for fname in os.listdir(directory):
        if not fname.lower().endswith((".txt", ".pdf")):
            continue
        path = os.path.join(directory, fname)
        try:
            raw = extract_text_from_file(path)
            cleaned = basic_clean(raw)
            docs.append(Document(name=fname, text=cleaned))
        except Exception as e:
            print(f"Failed to read {path}: {e}")
    return docs


def build_tfidf_embeddings(
    resumes: List[Document], job_descs: List[Document]
) -> Tuple[TfidfVectorizer, np.ndarray, np.ndarray]:
    corpus = [d.text for d in resumes] + [d.text for d in job_descs]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    n_resumes = len(resumes)
    resume_vecs = tfidf_matrix[:n_resumes]
    jd_vecs = tfidf_matrix[n_resumes:]
    return vectorizer, resume_vecs, jd_vecs


def compute_similarity_matrix(
    resume_vecs: np.ndarray, jd_vecs: np.ndarray
) -> np.ndarray:
    return cosine_similarity(resume_vecs, jd_vecs)


def extract_top_skills(
    vectorizer: TfidfVectorizer,
    jd_vec: np.ndarray,
    top_k: int = 20,
) -> List[str]:
    feature_names = np.array(vectorizer.get_feature_names_out())
    jd_array = jd_vec.toarray().ravel()
    if jd_array.size == 0:
        return []
    top_indices = jd_array.argsort()[::-1][:top_k]
    skills = feature_names[top_indices]
    # Filter out very short tokens
    return [s for s in skills if len(s) > 2]


def analyze_skill_gaps(
    vectorizer: TfidfVectorizer,
    resume_vec: np.ndarray,
    jd_vec: np.ndarray,
    top_k: int = 20,
) -> Tuple[List[str], List[str], List[str]]:
    top_skills = extract_top_skills(vectorizer, jd_vec, top_k=top_k)
    feature_names = np.array(vectorizer.get_feature_names_out())

    resume_array = resume_vec.toarray().ravel()
    jd_array = jd_vec.toarray().ravel()

    token_to_index: Dict[str, int] = {t: i for i, t in enumerate(feature_names)}

    missing: List[str] = []
    weak: List[str] = []
    strong: List[str] = []

    for skill in top_skills:
        idx = token_to_index.get(skill)
        if idx is None:
            missing.append(skill)
            continue
        r_val = resume_array[idx]
        j_val = jd_array[idx]
        if r_val == 0:
            missing.append(skill)
        elif r_val < 0.3 * j_val:
            weak.append(skill)
        else:
            strong.append(skill)

    return missing, weak, strong


def build_similarity_report() -> None:
    resumes = load_documents(RESUME_DIR)
    job_descs = load_documents(JD_DIR)

    if not resumes:
        print(f"No resumes found in: {RESUME_DIR}")
        return
    if not job_descs:
        print(f"No job descriptions found in: {JD_DIR}")
        return

    vectorizer, resume_vecs, jd_vecs = build_tfidf_embeddings(resumes, job_descs)
    sim_matrix = compute_similarity_matrix(resume_vecs, jd_vecs)

    resume_names = [d.name for d in resumes]
    jd_names = [d.name for d in job_descs]

    df_scores = pd.DataFrame(sim_matrix, index=resume_names, columns=jd_names)
    print("=== Resume–Job Description Similarity (Cosine, TF‑IDF) ===")
    print(df_scores.round(3))
    print()

    for i, resume in enumerate(resumes):
        for j, jd in enumerate(job_descs):
            score = sim_matrix[i, j]
            jd_vec = jd_vecs[j]
            resume_vec = resume_vecs[i]
            missing, weak, strong = analyze_skill_gaps(
                vectorizer, resume_vec, jd_vec, top_k=20
            )

            print("=" * 80)
            print(f"Resume: {resume.name}")
            print(f"Job Description: {jd.name}")
            print(f"Similarity score: {score:.3f}")
            print()
            print(f"Top JD skills ({len(missing) + len(weak) + len(strong)} terms):")
            print(", ".join(sorted(set(missing + weak + strong))) or "None")
            print()
            print("Missing skills (high importance in JD, absent in resume):")
            print(", ".join(missing) or "None")
            print()
            print("Weak skills (present but weaker than in JD):")
            print(", ".join(weak) or "None")
            print()
            print("Strong / well‑covered skills:")
            print(", ".join(strong) or "None")
            print()


if __name__ == "__main__":
    build_similarity_report()

