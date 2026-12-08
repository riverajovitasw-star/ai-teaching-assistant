#!/usr/bin/env python3
"""
Tamil AI Teaching Assistant - Web Application
Flask web server for browser-based Tamil AI assistant
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
import warnings
import whisper
import librosa
import numpy as np
import soundfile as sf
from werkzeug.utils import secure_filename

try:
    import pyttsx3

    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max

# Create uploads folder
os.makedirs("uploads", exist_ok=True)

# Load Whisper model
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")
print("Whisper model loaded!")


def get_ai_explanation(question):
    """Generate AI explanation in Tamil with expanded topics."""
    q = question.lower()

    responses = {
        # Mathematics - கணிதம்
        "கூட்டல்": "கூட்டல் என்பது இரண்டு அல்லது அதற்கு மேற்பட்ட எண்களை ஒன்றாக சேர்ப்பது. உதாரணம்: 5 + 3 = 8. இது கணிதத்தின் அடிப்படை செயல்பாடு.",
        "கழித்தல்": "கழித்தல் என்பது ஒரு எண்ணிலிருந்து மற்றொரு எண்ணை எடுப்பது. உதாரணம்: 10 - 4 = 6. இது கூட்டலின் எதிர் செயல்பாடு.",
        "பெருக்கல்": "பெருக்கல் என்பது ஒரு எண்ணை மற்றொரு எண்ணால் பல முறை கூட்டுவது. உதாரணம்: 4 × 3 = 12 (4 + 4 + 4 = 12).",
        "வகுத்தல்": "வகுத்தல் என்பது ஒரு எண்ணை சம பாகங்களாக பிரிப்பது. உதாரணம்: 12 ÷ 3 = 4. இது பெருக்கலின் எதிர் செயல்பாடு.",
        "பின்னம்": "பின்னம் என்பது ஒரு முழு எண்ணின் ஒரு பகுதியை குறிக்கும். உதாரணம்: 1/2 என்பது ஒரு பாதி, 1/4 என்பது கால் பங்கு.",
        # Science - அறிவியல்
        "ஒளிச்சேர்க்கை": "ஒளிச்சேர்க்கை என்பது தாவரங்கள் சூரிய ஒளியைப் பயன்படுத்தி உணவு தயாரிக்கும் செயல்முறை. இதில் கார்பன் டை ஆக்சைடு மற்றும் நீர் பயன்படுத்தப்படுகிறது.",
        "ஈர்ப்பு": "ஈர்ப்பு விசை என்பது பொருட்களை பூமியை நோக்கி இழுக்கும் விசை. இதனால் நாம் தரையில் நிற்க முடிகிறது.",
        "நீர் சுழற்சி": "நீர் சுழற்சி என்பது நீர் ஆவியாகி, மேகமாகி, மழையாக பெய்து மீண்டும் கடலுக்கு செல்லும் செயல்முறை.",
        "சூரிய குடும்பம்": "சூரிய குடும்பம் என்பது சூரியன் மற்றும் அதை சுற்றி வரும் 8 கோள்கள். பூமி மூன்றாவது கோள்.",
        "காற்று": "காற்று என்பது நகரும் வாயு. இது ஆக்ஸிஜன், நைட்ரஜன் மற்றும் பிற வாயுக்களின் கலவை.",
        # Social Science - சமூக அறிவியல்
        "சுதந்திர தினம்": "இந்திய சுதந்திர தினம் ஆகஸ்ட் 15, 1947 அன்று கொண்டாடப்படுகிறது. இந்த நாளில் இந்தியா பிரிட்டிஷ் ஆட்சியிலிருந்து விடுதலை பெற்றது.",
        "குடியரசு தினம்": "இந்திய குடியரசு தினம் ஜனவரி 26, 1950 அன்று கொண்டாடப்படுகிறது. இந்த நாளில் இந்திய அரசியலமைப்பு நடைமுறைக்கு வந்தது.",
        "தேசிய கொடி": "இந்திய தேசிய கொடியில் மூன்று நிறங்கள் உள்ளன - குங்குமப்பூ, வெள்ளை மற்றும் பச்சை. நடுவில் அசோக சக்கரம் உள்ளது.",
        "மகாத்மா காந்தி": "மகாத்மா காந்தி இந்திய சுதந்திர போராட்டத்தின் தலைவர். அவர் அகிம்சை வழியில் நம்பிக்கை கொண்டவர்.",
        "வரைபடம்": "வரைபடம் என்பது பூமியின் மேற்பரப்பை காகிதத்தில் காட்டும் படம். இது இடங்களை கண்டுபிடிக்க உதவுகிறது.",
        # Tamil Grammar - தமிழ் இலக்கணம்
        "உயிர் எழுத்து": "உயிர் எழுத்துக்கள் தமிழில் 12 உள்ளன: அ, ஆ, இ, ஈ, உ, ஊ, எ, ஏ, ஐ, ஒ, ஓ, ஔ. இவை தனித்து ஒலிக்கும்.",
        "மெய் எழுத்து": "மெய் எழுத்துக்கள் தமிழில் 18 உள்ளன: க், ங், ச், ஞ், ட், ண், த், ந், ப், ம், ய், ர், ல், வ், ழ், ள், ற், ன். இவை உயிர் எழுத்துடன் சேர்ந்து ஒலிக்கும்.",
        "உயிர்மெய்": "உயிர்மெய் என்பது மெய் எழுத்தும் உயிர் எழுத்தும் சேர்ந்தது. உதாரணம்: க் + அ = க, க் + ஆ = கா.",
        "பெயர்ச்சொல்": "பெயர்ச்சொல் என்பது ஒரு பொருள், இடம், நபர் அல்லது விஷயத்தின் பெயர். உதாரணம்: புத்தகம், சென்னை, ராம்.",
        "வினைச்சொல்": "வினைச்சொல் என்பது செயலை குறிக்கும் சொல். உதாரணம்: ஓடுதல், படித்தல், எழுதுதல்.",
        # English Grammar - ஆங்கில இலக்கணம்
        "noun": "Noun என்பது பெயர்ச்சொல். இது ஒரு நபர், இடம், பொருள் அல்லது விஷயத்தின் பெயர். உதாரணம்: book, school, teacher.",
        "verb": "Verb என்பது வினைச்சொல். இது செயலை குறிக்கும். உதாரணம்: run, read, write, play.",
        "adjective": "Adjective என்பது பெயரடை. இது பெயர்ச்சொல்லை விவரிக்கும். உதாரணம்: big, small, beautiful, red.",
        "pronoun": "Pronoun என்பது பெயர் பதிலீடு. இது பெயர்ச்சொல்லுக்கு பதிலாக பயன்படுத்தப்படும். உதாரணம்: I, you, he, she, it.",
        "tense": "Tense என்பது காலம். மூன்று காலங்கள் உள்ளன: Past (கடந்த காலம்), Present (நிகழ் காலம்), Future (எதிர் காலம்).",
    }

    for keyword, response in responses.items():
        if keyword in q:
            return response

    return f"'{question}' பற்றிய உங்கள் கேள்வி மிகவும் சுவாரஸ்யமானது. மேலும் விவரங்களுக்கு உங்கள் ஆசிரியரிடம் கேளுங்கள்."


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/process_audio", methods=["POST"])
def process_audio():
    """Process uploaded audio file - Whisper can handle webm directly."""
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files["audio"]

        if audio_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Save uploaded file
        filename = secure_filename("recording.webm")
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        audio_file.save(filepath)
        print(f"Audio file saved: {filepath}")

        # Load audio with librosa first (doesn't need ffmpeg in PATH)
        print("Loading audio with librosa...")
        try:
            audio_data, sr = librosa.load(filepath, sr=16000, mono=True)
            print(f"Audio loaded: {len(audio_data)} samples at {sr}Hz")
        except Exception as load_error:
            print(f"Audio loading error: {load_error}")
            import traceback

            print(traceback.format_exc())
            return (
                jsonify(
                    {"error": f"Could not load audio file. Error: {str(load_error)}"}
                ),
                500,
            )

        # Transcribe with Whisper using the loaded audio array
        print("Starting Whisper transcription...")
        try:
            result = whisper_model.transcribe(
                audio_data,
                language="ta",
                fp16=False,
                temperature=0.0,
                best_of=5,
                beam_size=5,
                condition_on_previous_text=False,
                verbose=True,
            )
            transcribed_text = result["text"].strip()
            print(f"Transcribed text: {transcribed_text}")
        except Exception as whisper_error:
            print(f"Whisper transcription error: {whisper_error}")
            import traceback

            print(traceback.format_exc())
            return (
                jsonify(
                    {
                        "error": f"Speech recognition failed. Please try again or use text input. Error: {str(whisper_error)}"
                    }
                ),
                500,
            )

        # If transcription is empty or too short, return helpful message
        if not transcribed_text or len(transcribed_text) < 2:
            return jsonify(
                {
                    "success": True,
                    "transcribed_text": "(ஒலி கண்டறியப்படவில்லை)",
                    "explanation": "மன்னிக்கவும், உங்கள் குரல் தெளிவாக கேட்கவில்லை. தயவுசெய்து மீண்டும் முயற்சிக்கவும். குறிப்பு: மைக்ரோஃபோனுக்கு அருகில் தெளிவாக பேசவும்.",
                    "audio_url": None,
                }
            )

        # Generate AI explanation
        explanation = get_ai_explanation(transcribed_text)

        # Generate speech (optional)
        output_audio = None
        if TTS_AVAILABLE:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 150)
                engine.setProperty("volume", 0.9)

                output_path = os.path.join(app.config["UPLOAD_FOLDER"], "response.wav")
                engine.save_to_file(explanation, output_path)
                engine.runAndWait()
                output_audio = "response.wav"
            except Exception as e:
                print(f"TTS error: {e}")

        return jsonify(
            {
                "success": True,
                "transcribed_text": transcribed_text,
                "explanation": explanation,
                "audio_url": f"/get_audio/{output_audio}" if output_audio else None,
            }
        )

    except Exception as e:
        import traceback

        error_details = traceback.format_exc()
        print(f"Error: {e}")
        print(f"Full traceback: {error_details}")
        return jsonify({"error": str(e)}), 500


@app.route("/get_audio/<filename>")
def get_audio(filename):
    """Serve generated audio file."""
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if os.path.exists(filepath):
        return send_file(filepath, mimetype="audio/wav")
    return "File not found", 404


@app.route("/text_query", methods=["POST"])
def text_query():
    """Process text query directly."""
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
    print("\n🌐 Starting web server...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop the server\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
