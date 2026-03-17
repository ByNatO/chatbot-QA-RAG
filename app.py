import os
import uuid
import logging
from flask import Flask, render_template, request, session, jsonify, redirect, url_for, flash
import pypdf
import tempfile
import pickle
import faiss
import numpy as np
from src import rag

# Configure logging (less verbose)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")

UPLOAD_FOLDER = 'data/raw'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# Directory to persist user indexes (survives reloads)
INDEX_STORAGE_DIR = 'models/user_indexes'
os.makedirs(INDEX_STORAGE_DIR, exist_ok=True)

def extract_text_from_pdf(filepath, max_pages=10):
    reader = pypdf.PdfReader(filepath)
    num_pages = min(len(reader.pages), max_pages)
    text = ""
    for i in range(num_pages):
        page = reader.pages[i]
        text += page.extract_text() or ""
        text += "\n\n"
    return text.strip()

def save_user_data(user_id, index, chunks):
    """Persist index and chunks to disk."""
    data = {
        'chunks': chunks,
        'index_bytes': faiss.serialize_index(index)
    }
    with open(os.path.join(INDEX_STORAGE_DIR, f"{user_id}.pkl"), 'wb') as f:
        pickle.dump(data, f)

def load_user_data(user_id):
    """Load user data from disk."""
    path = os.path.join(INDEX_STORAGE_DIR, f"{user_id}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        data = pickle.load(f)
    index = faiss.deserialize_index(data['index_bytes'])
    return {'index': index, 'chunks': data['chunks']}

@app.errorhandler(413)
def too_large(e):
    flash("File is too large. Maximum size is 16 MB.", "danger")
    return redirect(url_for('index'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'user_id' not in session:
        session['user_id'] = str(uuid.uuid4())
    user_id = session['user_id']

    method = request.form.get('method')
    if method not in ['text', 'pdf']:
        flash("Invalid input method.", "danger")
        return redirect(url_for('index'))

    text = ""
    if method == 'text':
        text = request.form.get('text', '').strip()
        if not text:
            flash("Please paste some text.", "danger")
            return redirect(url_for('index'))
    else:  # pdf
        file = request.files.get('file')
        if not file or file.filename == '':
            flash("Please select a PDF file.", "danger")
            return redirect(url_for('index'))
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name
        try:
            text = extract_text_from_pdf(tmp_path, max_pages=10)
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            flash("Could not extract text from PDF. The file may be corrupted or password protected.", "danger")
            return redirect(url_for('index'))
        finally:
            os.unlink(tmp_path)
        if not text:
            flash("No text could be extracted from the PDF. It may contain only images.", "danger")
            return redirect(url_for('index'))

    try:
        chunks = rag.split_text(text, rag.CHUNK_SIZE, rag.CHUNK_OVERLAP)
        index, valid_chunks = rag.create_vector_store(chunks)
        if index is None or not valid_chunks:
            flash("Failed to create search index. Check Ollama connection.", "danger")
            return redirect(url_for('index'))
    except Exception as e:
        logger.exception("Error during index creation")
        flash(f"An error occurred: {str(e)}", "danger")
        return redirect(url_for('index'))

    save_user_data(user_id, index, valid_chunks)
    logger.info(f"Index created for user {user_id} with {len(valid_chunks)} chunks")
    flash("Document processed successfully! You can now ask questions.", "success")
    return redirect(url_for('chat'))

@app.route('/chat')
def chat():
    if 'user_id' not in session:
        flash("Please upload a document first.", "warning")
        return redirect(url_for('index'))
    user_data = load_user_data(session['user_id'])
    if not user_data:
        flash("Your session has expired. Please upload the document again.", "warning")
        return redirect(url_for('index'))
    return render_template('chat.html')

@app.route('/ask', methods=['POST'])
def ask():
    if 'user_id' not in session:
        return jsonify({'error': 'No active session', 'success': False}), 401

    user_data = load_user_data(session['user_id'])
    if not user_data:
        return jsonify({'error': 'No document indexed for this session', 'success': False}), 400

    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({'error': 'Missing query', 'success': False}), 400

    query = data['query'].strip()
    if not query:
        return jsonify({'error': 'Empty query', 'success': False}), 400

    try:
        results = rag.search_similar(query, user_data['index'], user_data['chunks'], k=rag.TOP_K)
        if not results:
            answer = "I couldn't find any relevant information in the document."
            sources = []
            success = True
        else:
            prompt = rag.generate_prompt(query, results)
            answer, success = rag.get_ollama_response(prompt)
            sources = [{'chunk': chunk, 'score': float(score)} for chunk, score in results]
        return jsonify({
            'answer': answer,
            'sources': sources,
            'success': success
        })
    except Exception as e:
        logger.exception("Error during /ask")
        return jsonify({'error': f'Internal server error: {str(e)}', 'success': False}), 500

@app.route('/clear', methods=['POST'])
def clear():
    if 'user_id' in session:
        user_id = session['user_id']
        path = os.path.join(INDEX_STORAGE_DIR, f"{user_id}.pkl")
        if os.path.exists(path):
            os.remove(path)
        session.clear()
    flash("Session cleared.", "info")
    return redirect(url_for('index'))

if __name__ == '__main__':
    # Optional startup check (not required)
    try:
        import requests
        r = requests.get(f"{rag.OLLAMA_URL}/api/tags", timeout=5)
        if r.status_code == 200:
            logger.info("Ollama is reachable")
    except:
        logger.warning("Ollama not reachable at startup")
    app.run(debug=True)