# Resume–Job Description Matching System

This project measures how well a resume matches a job description using NLP techniques in Python.

### Features
- **Supports text/PDF**: Load resumes and job descriptions from `.txt` or `.pdf` files.
- **Text preprocessing**: Cleans and normalizes text (lowercasing, basic tokenization).
- **TF‑IDF embeddings**: Converts documents to TF‑IDF vectors.
- **Cosine similarity**: Computes similarity scores between resumes and job descriptions.
- **Skill gap analysis**: Highlights missing or weak skills in each resume relative to a job description.

### Project Structure
- **`resume_matcher.py`**: Core logic and a simple CLI for running comparisons.
- **`requirements.txt`**: Python dependencies.
- **`data/resumes`**: Put your resume files here (`.txt` or `.pdf`).
- **`data/job_descriptions`**: Put your job description files here (`.txt` or `.pdf`).

You may need to create the `data/resumes` and `data/job_descriptions` folders yourself.

### Installation

1. **Create and activate a virtual environment** (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Usage

1. Place resume files in `data/resumes` and job descriptions in `data/job_descriptions`.
2. Run:

```bash
python resume_matcher.py
```

This will:
- Compute similarity scores between each resume and each job description.
- Print a table of similarity scores.
- For each resume–job pair, list:
  - The top skills from the job description.
  - Which of those skills are missing or weak in the resume.

### Notes
- The current implementation uses TF‑IDF for embeddings, which is a strong baseline. You can extend it later to use sentence embeddings (e.g. with `sentence-transformers`) if you want deeper semantic matching.
- "Skills" here are extracted automatically as important tokens from the job description; for production use you might want to plug in a curated skills list or use more advanced NLP (NER, POS tagging, etc.).

