#!/usr/bin/env python3
"""
Automatic runner for Tamil AI Teaching Assistant.
No user input required - records for 5 seconds automatically.
"""

import os
import warnings
import whisper
import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa

try:
    import pyttsx3

    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

warnings.filterwarnings("ignore")


def print_progress(message):
    print(f"🔄 {message}")


def print_success(message):
    print(f"✅ {message}")


def print_error(message):
    print(f"❌ {message}")


print("=" * 60)
print("🎓 Tamil AI Teaching Assistant - AUTO MODE")
print("=" * 60)
print()

# STEP 1: Record
print("=" * 50)
print("STEP 1: RECORDING (5 seconds)")
print("=" * 50)
print_progress("Recording will start in 2 seconds...")
print("🎤 Get ready to speak your Tamil question!")
print()

import time

time.sleep(2)

duration = 5
sample_rate = 16000

print_progress(f"🔴 RECORDING NOW for {duration} seconds...")
print("🎤 SPEAK NOW!")
print()

try:
    audio_data = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
    )
    sd.wait()

    output_file = "recorded_input.wav"
    sf.write(output_file, audio_data, sample_rate)
    print_success("Recording completed!")

except Exception as e:
    print_error(f"Recording failed: {e}")
    exit(1)

# STEP 2: Speech to Text
print("\n" + "=" * 50)
print("STEP 2: SPEECH TO TEXT")
print("=" * 50)

print_progress("Loading Whisper model...")

try:
    model = whisper.load_model("base")
    print_success("Whisper model loaded!")

    print_progress("Converting Tamil speech to text...")

    # Use librosa to load audio (no ffmpeg needed)
    audio_data, sr = librosa.load(output_file, sr=16000, mono=True)

    result = model.transcribe(audio_data, language="ta", fp16=False)
    transcribed_text = result["text"]

    print_success("Speech to text completed!")
    print(f"📝 You said: {transcribed_text}")

except Exception as e:
    print_error(f"Speech to text failed: {e}")
    print("\n💡 Possible reasons:")
    print("   - No speech detected (too quiet)")
    print("   - Background noise too loud")
    print("   - Microphone not working")
    exit(1)

# STEP 3: AI Explanation
print("\n" + "=" * 50)
print("STEP 3: AI EXPLANATION")
print("=" * 50)

print_progress("Generating AI explanation...")

responses = {
    "கணிதம்": "கணிதம் என்பது எண்கள், வடிவங்கள் மற்றும் பாதர்ன்களைப் பற்றிய அறிவியல். இது நமது அன்றாட வாழ்க்கையில் மிகவும் பயனுள்ளது.",
    "அறிவியல்": "அறிவியல் என்பது இயற்கை உலகத்தைப் பற்றி அறிந்து கொள்வது. இது கவனிப்பு, சோதனை மற்றும் ஆராய்ச்சி மூலம் கற்றுக்கொள்கிறோம்.",
    "தமிழ்": "தமிழ் உலகின் மிகப் பழமையான மொழிகளில் ஒன்று. இது தமிழ்நாட்டின் அதிகாரப்பூர்வ மொழி.",
}

explanation = None
for keyword, response in responses.items():
    if keyword in transcribed_text.lower():
        explanation = response
        break

if not explanation:
    explanation = f"'{transcribed_text}' பற்றிய உங்கள் கேள்வி மிகவும் சுவாரஸ்யமானது."

print_success("AI explanation generated!")
print(f"🤖 AI says: {explanation}")

# STEP 4: Text to Speech
print("\n" + "=" * 50)
print("STEP 4: TEXT TO SPEECH")
print("=" * 50)

print_progress("Converting to Tamil speech...")

try:
    if TTS_AVAILABLE:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 0.9)
        engine.save_to_file(explanation, "output.wav")
        engine.runAndWait()
        print_success("Tamil audio generated: output.wav")
    else:
        with open("output.txt", "w", encoding="utf-8") as f:
            f.write(explanation)
        print_success("Text saved to: output.txt")

except Exception as e:
    print_error(f"TTS failed: {e}")
    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(explanation)
    print_success("Text saved to: output.txt")

# Final Result
print("\n" + "=" * 50)
print("✅ COMPLETED SUCCESSFULLY!")
print("=" * 50)
print()
print("📁 Files created:")
print("   - recorded_input.wav (your recording)")
print("   - output.wav (AI response audio)")
print()
print("🎵 Play output.wav to hear the AI's Tamil explanation!")
print()
print("🙏 Thank you for using the Tamil AI Teaching Assistant!")
