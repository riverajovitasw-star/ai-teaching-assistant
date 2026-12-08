#!/usr/bin/env python3
"""
Create a test audio file using Google Text-to-Speech
"""

try:
    from gtts import gTTS
    from pydub import AudioSegment
    import os

    print("🎤 Creating test Tamil audio file...")

    # Tamil question
    tamil_text = "கணிதம் என்றால் என்ன"

    # Create audio using Google TTS
    tts = gTTS(text=tamil_text, lang="ta")
    tts.save("temp_input.mp3")

    # Convert MP3 to WAV
    print("🔄 Converting to WAV format...")
    audio = AudioSegment.from_mp3("temp_input.mp3")
    audio.export("input.wav", format="wav")

    # Clean up temp file
    os.remove("temp_input.mp3")

    print("✅ Test audio file created: input.wav")
    print(f"📝 Content: {tamil_text}")
    print("\n🚀 Now you can run: py tamil_ai_teacher.py")

except ImportError as e:
    print(f"❌ Missing library: {e}")
    print("Install with: py -m pip install gtts pydub")
except Exception as e:
    print(f"❌ Error: {e}")
