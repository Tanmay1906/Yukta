# legal_analyzer.py
# Legal Document Analyzer with NLP + Spelling Correction + Flask Web App

import os
import uuid
import logging
import spacy
import subprocess
import sys
import pdfplumber
from collections import Counter
from spellchecker import SpellChecker
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"pdf"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# Create uploads folder if missing
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger("legal_analyzer")

def load_spacy_model(model="en_core_web_sm"):
    try:
        return spacy.load(model)
    except OSError:
        log.info(f"Model '{model}' not found. Attempting to download...")
        subprocess.check_call([sys.executable, "-m", "spacy", "download", model])
        return spacy.load(model)

try:
    nlp = load_spacy_model()
except Exception as e:
    log.error(f"Failed to load SpaCy model: {e}")
    nlp = None

app = Flask(__name__, template_folder="templates", static_folder="uploads/static")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ------- Helpers -------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from PDF using pdfplumber. Returns empty string if none found."""
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        log.error(f"Error reading PDF {pdf_path}: {e}")
    return text.strip()

def correct_spelling(text: str) -> str:
    """Very lightweight spelling correction: correct alphabetic tokens only."""
    spell = SpellChecker()
    corrected_words = []
    for token in text.split():
        # preserve punctuation tokens and numbers
        if token.isalpha():
            corrected = spell.correction(token)
            corrected_words.append(corrected if corrected else token)
        else:
            corrected_words.append(token)
    return " ".join(corrected_words)

def analyze_legal_doc(text: str):
    """Return (entities, keywords, summary)."""
    if not nlp or not text or len(text.strip()) == 0:
        return [], [], ""
    doc = nlp(text)

    # Named entities (text, label)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Top keywords: non-stop alphabetic tokens (lowercased) frequency
    words = [token.text.lower() for token in doc if token.is_alpha and not token.is_stop]
    keywords = Counter(words).most_common(10)

    # Simple summary: first 3 sentences (or fewer)
    sentences = list(doc.sents)
    summary = " ".join([sent.text.strip() for sent in sentences[:3]]) if sentences else ""

    return entities, keywords, summary


# ------- Routes -------
@app.route("/", methods=["GET", "POST"])
def index():
    entities = []
    keywords = []
    summary = ""
    error = None

    if request.method == "POST":
        file = request.files.get("pdf_file")
        if not file or file.filename == "":
            error = "No file selected. Please upload a PDF file."
            log.warning(error)
            return render_template("index.html", entities=entities, keywords=keywords, summary=summary, error=error)

        filename = file.filename
        if not allowed_file(filename):
            error = "Only PDF files are allowed."
            log.warning(f"Disallowed file type: {filename}")
            return render_template("index.html", entities=entities, keywords=keywords, summary=summary, error=error)

        safe_name = secure_filename(filename)
        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)

        try:
            file.save(save_path)
            log.info(f"Saved uploaded file to {save_path}")

            raw_text = extract_text_from_pdf(save_path)
            if not raw_text:
                error = "❌ No text found in the uploaded PDF."
                log.info(error)
            else:
                # Optional: apply spelling correction (can be slow for very large docs)
                corrected_text = correct_spelling(raw_text)
                entities, keywords, summary = analyze_legal_doc(corrected_text)

        except Exception as e:
            log.error(f"Error processing uploaded file: {e}")
            error = f"An error occurred while processing the file. Please try again."

        finally:
            # Remove uploaded file to keep server clean
            try:
                if os.path.exists(save_path):
                    os.remove(save_path)
                    log.debug(f"Deleted uploaded file {save_path}")
            except Exception as ex:
                log.error(f"Failed to remove uploaded file {save_path}: {ex}")

    return render_template(
        "index.html",
        entities=entities,
        keywords=keywords,
        summary=summary,
        error=error
    )

@app.route("/health")
def health():
    return "OK", 200

# ------- Run -------
if __name__ == "__main__":
    # Use debug=False in production. Debug=True is useful while developing.
    app.run(debug=True, host="0.0.0.0", port=5000)
    