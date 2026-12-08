#!/usr/bin/env python3
"""
Tamil AI Teaching Assistant - With Improved RAG Summarization
"""

from flask import Flask, render_template, request, jsonify
import os
import whisper
import librosa
import re

# Import RAG pipeline
try:
    from rag_pipeline_simple import retrieve_context, load_vector_db

    RAG_AVAILABLE = True
    RAG_TYPE = "simple"
    print("✅ Simple RAG pipeline loaded successfully")
except Exception as e:
    RAG_AVAILABLE = False
    RAG_TYPE = None
    print(f"⚠️  RAG pipeline not available: {e}")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs("uploads", exist_ok=True)

print("Loading Whisper AI model...")
whisper_model = whisper.load_model("base")
print("Whisper AI model loaded!")


def try_ollama_summary(question, context):
    """Try to use Ollama for AI summarization."""
    try:
        import requests

        prompt = f"""நீங்கள் ஒரு 10ஆம் வகுப்பு தமிழ் ஆசிரியர். கீழே கொடுக்கப்பட்ட பாடப்புத்தக பகுதியை படித்து, மாணவரின் கேள்விக்கு தெளிவான தமிழில் விரிவாக பதில் சொல்லுங்கள்.

பாடப்புத்தக உள்ளடக்கம்:
{context[:3000]}

மாணவர் கேள்வி: {question}

பதில் (தமிழில், விரிவாக, புரிந்துகொள்ள எளிதாக):"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2:3b", "prompt": prompt, "stream": False},
            timeout=45,
        )

        if response.status_code == 200:
            return response.json()["response"].strip()
    except:
        return None


def create_extractive_summary(chunks, question):
    """Create a good extractive summary from chunks."""
    if not chunks:
        return None

    # Collect all text
    all_sentences = []
    sources = []

    for chunk in chunks[:5]:
        if chunk["similarity"] > 0.15:
            text = chunk["text"].strip()
            text = re.sub(r"\s+", " ", text)

            # Split into sentences
            for sent in text.split("."):
                sent = sent.strip()
                if len(sent) > 30:  # Meaningful sentences only
                    all_sentences.append(sent)

            source = (
                f"{chunk['metadata']['subject']} (பக்கம் {chunk['metadata']['page']})"
            )
            if source not in sources:
                sources.append(source)

    # Take best sentences
    summary_text = ". ".join(all_sentences[:8]) + "."

    # Build answer
    answer = summary_text
    answer += "\n\n━━━━━━━━━━━━━━━━━━━━"
    answer += f"\n📚 மூலம்: {sources[0]}"
    if len(sources) > 1:
        answer += f"\n📄 கூடுதல் குறிப்பு: {', '.join(sources[1:3])}"

    return answer


def get_ai_explanation(question):
    """Generate AI explanation using RAG."""

    if RAG_AVAILABLE:
        try:
            db = load_vector_db()
            if db is not None:
                context, chunks = retrieve_context(question, top_k=5)

                if context and chunks:
                    avg_sim = sum(c["similarity"] for c in chunks) / len(chunks)
                    print(f"Query: {question[:50]}... | Similarity: {avg_sim:.3f}")

                    if avg_sim > 0.15:
                        # Try Ollama first
                        ollama_answer = try_ollama_summary(question, context)
                        if ollama_answer:
                            sources = [
                                f"{c['metadata']['subject']} (பக்கம் {c['metadata']['page']})"
                                for c in chunks[:2]
                            ]
                            return (
                                ollama_answer
                                + f"\n\n━━━━━━━━━━━━━━━━━━━━\n📚 மூலம்: {sources[0]}"
                            )

                        # Fallback to extractive
                        extractive = create_extractive_summary(chunks, question)
                        if extractive:
                            return extractive
        except Exception as e:
            print(f"RAG error: {e}")

    # Final fallback
    return f"'{question}' பற்றிய கேள்விக்கு பாடப்புத்தகத்தில் நேரடி பதில் கிடைக்கவில்லை. தயவுசெய்து ஆசிரியரிடம் கேளுங்கள்."


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process_audio", methods=["POST"])
def process_audio():
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files["audio"]
        if audio_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], "recording.webm")
        audio_file.save(filepath)

        audio_data, sr = librosa.load(filepath, sr=16000, mono=True)

        result = whisper_model.transcribe(
            audio_data,
            language="ta",
            fp16=False,
            temperature=0.0,
            best_of=5,
            beam_size=5,
        )
        transcribed_text = result["text"].strip()

        if not transcribed_text:
            return jsonify(
                {
                    "success": True,
                    "transcribed_text": "(ஒலி கண்டறியப்படவில்லை)",
                    "explanation": "தெளிவாக பேசி மீண்டும் முயற்சிக்கவும்.",
                }
            )

        explanation = get_ai_explanation(transcribed_text)

        return jsonify(
            {
                "success": True,
                "transcribed_text": transcribed_text,
                "explanation": explanation,
            }
        )

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/text_query", methods=["POST"])
def text_query():
    try:
        data = request.get_json()
        question = data.get("question", "")

        if not question:
            return jsonify({"error": "No question provided"}), 400

        explanation = get_ai_explanation(question)

        return jsonify(
            {"success": True, "question": question, "explanation": explanation}
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🎓 Tamil AI Teaching Assistant - Web Server")
    print("=" * 60)

    if RAG_AVAILABLE:
        db = load_vector_db()
        if db:
            count = len(db.get("texts", []))
            print(f"✅ RAG Mode: {count} textbook chunks loaded")
            print("📚 Class 10 Samacheer Kalvi support enabled")

            # Check for Ollama
            try:
                import requests

                requests.get("http://localhost:11434", timeout=2)
                print("🤖 Ollama detected - AI summarization enabled!")
            except:
                print("📝 Ollama not found - using extractive summaries")
                print("   Install Ollama for better answers: https://ollama.com")
        else:
            print("⚠️  RAG database empty")
    else:
        print("📝 Basic mode")

    print("\n🌐 Starting server...")
    print("📱 Open browser: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
