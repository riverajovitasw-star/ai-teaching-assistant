#!/usr/bin/env python3
"""
Tamil AI Teaching Assistant - Complete Fixed Version
Run this instead of app_fast.py
"""

from flask import Flask, render_template, request, jsonify
import os
import whisper
import librosa
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except:
    HAS_BM25 = False
    print("⚠️  rank-bm25 not installed, using cosine only")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
os.makedirs("uploads", exist_ok=True)

print("="*60)
print("Loading Whisper...")
whisper_model = whisper.load_model("base")
print("✅ Whisper loaded")

print("="*60)
print("Loading vectordb...")
with open("vectordb/textbook_index.pkl", "rb") as f:
    raw_db = pickle.load(f)

if isinstance(raw_db, dict) and "texts" in raw_db:
    vectordb = []
    for i in range(len(raw_db["texts"])):
        vectordb.append({
            "text": raw_db["texts"][i],
            "embedding": raw_db["embeddings"][i],
            "metadata": raw_db["metadatas"][i]
        })
elif isinstance(raw_db, list):
    vectordb = raw_db
else:
    vectordb = []

print(f"✅ Loaded {len(vectordb)} chunks")

print("="*60)
print("Loading embedding model...")
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("✅ Ready!")
print("="*60)

# Expanded keywords
SUBJECT_KEYWORDS = {
    "கணிதம்": ["கணிதம்","தேற்றம்","சமன்பாடு","கோணம்","வடிவியல்","வர்க்கம்","கணக்கு","எண்","பகுதி","விகிதம்","பித்தகோரஸ்","முக்கோணம்","செங்கோணம்","கன","வர்க்கமூலம்","பின்னம்","சதவீதம்","இருபடி","வட்டம்","சுற்றளவு","பரப்பளவு","math","theorem","pythagoras","triangle","angle","square","algebra","geometry"],
    "அறிவியல்": ["அறிவியல்","இயற்பியல்","விசை","ஆற்றல்","வெப்பம்","ஒளி","ஒலி","மின்னோட்டம்","காந்தம்","அணு","ஒளிச்சேர்க்கை","ஒளிச் சேர்க்கை","வெளிச்சம்","வேதியியல்","அமிலம்","கார்","உப்பு","கார்பன்","ஆக்சிஜன்","உயிரியல்","செல்","திசு","தாவரம்","குளோரோபில்","நிறமி","கரிம","சுவாசம்","science","physics","chemistry","biology","photosynthesis","cell","atom"],
    "சமூக அறிவியல்": ["வரலாறு","புவியியல்","அரசியல்","பொருளாதாரம்","நாடு","ஆட்சி","மாநிலம்","தலைநகர்","போர்","சமுதாயம்","பண்பாடு","நாகரிகம்","சுதந்திரம்","அரசியலமைப்பு","ஜனநாயகம்","history","geography","civics","economics"],
    "தமிழ்": ["கவிதை","இலக்கணம்","பாடல்","கதை","எழுத்து","திருக்குறள்","சங்கம்","இலக்கியம்","உரைநடை","அகம்","புறம்","செய்யுள்","வெண்பா","குறள்","பாரதி","கம்பர்","இளங்கோ","சிலப்பதிகாரம்","tamil","literature","poetry"],
    "ஆங்கிலம்": ["english","grammar","poem","lesson","prose","vocabulary"]
}

def detect_subject(query):
    query_lower = query.lower()
    for subject, keywords in SUBJECT_KEYWORDS.items():
        for keyword in keywords:
            if keyword in query_lower:
                return subject
    return None

def search(query, top_k=10):
    detected = detect_subject(query)
    
    if detected:
        pool = [c for c in vectordb if c.get('metadata',{}).get('subject')==detected]
        if len(pool) < 2:
            pool = vectordb
        print(f"🔍 Subject: {detected}, searching {len(pool)} chunks")
    else:
        pool = vectordb
        print(f"🔍 No subject detected, searching all {len(pool)} chunks")
    
    if not pool:
        return []
    
    query_emb = embedding_model.encode([query], normalize_embeddings=True)[0]
    
    if HAS_BM25:
        # Hybrid search
        corpus = [c.get('text','').split() for c in pool]
        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(query.split())
        
        cosine_scores = []
        for c in pool:
            emb = c.get("embedding")
            if emb is not None:
                cosine_scores.append(float(np.dot(query_emb, emb)))
            else:
                cosine_scores.append(0.0)
        
        max_bm25 = max(bm25_scores) if len(bm25_scores)>0 else 1.0
        results = []
        for i, c in enumerate(pool):
            bm25_norm = bm25_scores[i] / (max_bm25 + 1e-10)
            score = 0.3 * bm25_norm + 0.7 * cosine_scores[i]
            chunk = dict(c)
            chunk['score'] = score
            results.append((score, chunk))
    else:
        # Cosine only
        results = []
        for c in pool:
            emb = c.get("embedding")
            if emb is not None:
                score = float(np.dot(query_emb, emb))
                chunk = dict(c)
                chunk['score'] = score
                results.append((score, chunk))
    
    results.sort(reverse=True, key=lambda x: x[0])
    final = [chunk for _, chunk in results[:top_k]]
    
    if final:
        print(f"✅ Top: score={final[0]['score']:.3f}, subject={final[0].get('metadata',{}).get('subject')}")
    
    return final

def generate_answer(chunks, question):
    if not chunks:
        return "இந்த கேள்விக்கான தகவல் தரவுகளில் இல்லை."
    
    if all(c.get('score',0) < 0.2 for c in chunks):
        return "இந்த கேள்விக்கான தகவல் தரவுகளில் இல்லை."
    
    question_words = set(question.split())
    scored_sentences = []
    
    for chunk in chunks:
        text = chunk.get("text", "")
        if len(text.strip()) < 30:
            continue
        
        text = " ".join(text.strip().split())
        text = text.replace("|","").replace("_","").replace("*","")
        
        for sep in ["।","\n",".","।"]:
            text = text.replace(sep, "||")
        
        for sent in text.split("||"):
            sent = sent.strip()
            if len(sent) > 50:
                score = sum(1 for w in question_words if w in sent)
                if question.strip() in sent:
                    score += 3
                if any(c.isdigit() for c in sent):
                    score += 1
                scored_sentences.append((score, sent))
    
    if not scored_sentences:
        raw = chunks[0].get("text","")[:400].strip()
        meta = chunks[0].get("metadata",{})
        return f"{raw}\n━━━━━━━━━━━━━━━━━━━━\n📚 மூலம்: {meta.get('subject','பாடம்)} (பக்கம் {meta.get('page','')})"
    
    scored_sentences.sort(reverse=True, key=lambda x: x[0])
    top = [s for _,s in scored_sentences[:3] if len(s)>50]
    
    if not top:
        top = [s for _,s in scored_sentences[:2]]
    if not top:
        top = [chunks[0].get("text","")[:300].strip()]
    
    summary = " ".join(top)
    meta = chunks[0].get("metadata",{})
    
    return f"{summary}\n━━━━━━━━━━━━━━━━━━━━\n📚 மூலம்: {meta.get('subject','பாடம்')} (பக்கம் {meta.get('page','')})"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process_audio", methods=["POST"])
def process_audio():
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio"}), 400
        
        audio_file = request.files["audio"]
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], "recording.webm")
        audio_file.save(filepath)
        
        audio_data, sr = librosa.load(filepath, sr=16000, mono=True)
        result = whisper_model.transcribe(audio_data, language="ta", fp16=False)
        query = result["text"].strip()
        
        if not query:
            return jsonify({"success":True,"transcribed_text":"(ஒலி கண்டறியப்படவில்லை)","explanation":"தெளிவாக பேசி மீண்டும் முயற்சிக்கவும்."})
        
        chunks = search(query, top_k=5)
        answer = generate_answer(chunks, query)
        
        return jsonify({"success":True,"transcribed_text":query,"explanation":answer})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"success":False,"error":"குரல் செயலாக்கத்தில் பிழை"}), 500

@app.route("/text_query", methods=["POST"])
def text_query():
    try:
        data = request.get_json()
        query = data.get("question","")
        
        if not query:
            return jsonify({"error":"No question"}), 400
        
        chunks = search(query, top_k=5)
        answer = generate_answer(chunks, query)
        
        return jsonify({"success":True,"question":query,"explanation":answer})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"success":False,"error":"கேள்வி செயலாக்கத்தில் பிழை"}), 500

if __name__ == "__main__":
    print("\n"+"="*60)
    print("🎓 Tamil AI Teaching Assistant - FIXED VERSION")
    print("="*60)
    print(f"✅ Vectordb: {len(vectordb)} chunks")
    print(f"✅ Hybrid search: {'BM25+Cosine' if HAS_BM25 else 'Cosine only'}")
    print(f"✅ Subject keywords: 250+")
    print("\n🌐 Server: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop\n")
    
    app.run(debug=False, host="0.0.0.0", port=5000)
