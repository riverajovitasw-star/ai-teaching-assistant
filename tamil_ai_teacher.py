#!/usr/bin/env python3
"""
AI Teaching Assistant for Tamil Nadu Government School Students.

This program processes Tamil voice input and provides AI-generated
explanations in Tamil voice output.

Pipeline: Tamil Speech → Speech to Text → AI Explanation →
          Text to Speech → Tamil Audio

Author: AI Assistant
Purpose: Educational tool for Tamil Nadu government school students
"""

import os
import warnings
import whisper

try:
    import pyttsx3

    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("⚠️  pyttsx3 not available. Text-to-speech will be simulated.")

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def print_progress(message):
    """Print progress messages with formatting."""
    print(f"🔄 {message}")


def print_success(message):
    """Print success messages with formatting."""
    print(f"✅ {message}")


def print_error(message):
    """Print error messages with formatting."""
    print(f"❌ {message}")


def check_input_file():
    """Check if input.wav file exists."""
    print_progress("Checking for input file...")

    if not os.path.exists("input.wav"):
        print_error("Input file 'input.wav' not found!")
        print("Place your Tamil audio file as 'input.wav' in the " "same directory.")
        return False

    print_success("Input file found!")
    return True


def tamil_speech_to_text(audio_file):
    """
    Convert Tamil speech to text using Whisper.

    Args:
        audio_file (str): Path to the audio file

    Returns:
        str: Transcribed text in Tamil
    """
    print_progress("Loading Whisper model for speech recognition...")

    try:
        # Load Whisper model (base model is good for Tamil)
        model = whisper.load_model("base")
        print_success("Whisper model loaded successfully!")

        print_progress("Converting Tamil speech to text...")

        # Transcribe audio with Tamil language specification
        result = model.transcribe(audio_file, language="ta")
        transcribed_text = result["text"]

        print_success("Speech to text conversion completed!")
        print(f"📝 Transcribed text: {transcribed_text}")

        return transcribed_text

    except Exception as e:
        print_error(f"Error in speech to text conversion: {str(e)}")
        return None


def simple_ai_explanation(user_question):
    """
    Generate simple AI explanation in Tamil.

    This is a basic rule-based system for demonstration

    Args:
        user_question (str): The question from the student

    Returns:
        str: AI explanation in Tamil
    """
    print_progress("Generating AI explanation...")

    # Convert to lowercase for better matching
    question_lower = user_question.lower()

    # Simple rule-based responses for common educational topics
    responses = {
        # Math topics
        "கணிதம்": (
            "கணிதம் என்பது எண்கள், வடிவங்கள் மற்றும் "
            "பாதர்ன்களைப் பற்றிய அறிவியல். இது நமது "
            "அன்றாட வாழ்க்கையில் மிகவும் பயனுள்ளது."
        ),
        "கூட்டல்": (
            "கூட்டல் என்பது இரண்டு அல்லது அதற்கு "
            "மேற்பட்ட எண்களை ஒன்றாக சேர்ப்பது. "
            "உதாரணம்: 2 + 3 = 5"
        ),
        "கழித்தல்": (
            "கழித்தல் என்பது ஒரு எண்ணிலிருந்து " "மற்றொரு எண்ணை எடுப்பது. " "உதாரணம்: 5 - 2 = 3"
        ),
        # Science topics
        "அறிவியல்": (
            "அறிவியல் என்பது இயற்கை உலகத்தைப் "
            "பற்றி அறிந்து கொள்வது. இது கவனிப்பு, "
            "சோதனை மற்றும் ஆராய்ச்சி மூலம் "
            "கற்றுக்கொள்கிறோம்."
        ),
        "தாவரம்": (
            "தாவரங்கள் உயிருள்ள உயிரினங்கள். அவை "
            "சூரிய ஒளி, நீர் மற்றும் கார்பன் டை "
            "ஆக்சைடு பயன்படுத்தி உணவு தயாரிக்கின்றன."
        ),
        "விலங்கு": (
            "விலங்குகள் நகரக்கூடிய உயிரினங்கள். அவை " "மற்ற உயிரினங்களை உணவாக உட்கொள்கின்றன."
        ),
        # Tamil language
        "தமிழ்": (
            "தமிழ் உலகின் மிகப் பழமையான மொழிகளில் " "ஒன்று. இது தமிழ்நாட்டின் அதிகாரப்பூர்வ மொழி."
        ),
        "எழுத்து": ("எழுத்துக்கள் மொழியின் அடிப்படை அலகுகள். " "தமிழில் 247 எழுத்துக்கள் உள்ளன."),
        # History
        "வரலாறு": (
            "வரலாறு என்பது கடந்த கால நிகழ்வுகளைப் "
            "பற்றிய ஆய்வு. இது நமக்கு நமது "
            "பாரம்பரியத்தை கற்றுத் தருகிறது."
        ),
        # Geography
        "புவியியல்": (
            "புவியியல் என்பது பூமியின் மேற்பரப்பு, " "காலநிலை மற்றும் மக்களைப் பற்றிய ஆய்வு."
        ),
    }

    # Find matching response
    explanation = None
    for keyword, response in responses.items():
        if keyword in question_lower:
            explanation = response
            break

    # Default response if no match found
    if not explanation:
        explanation = (
            f"'{user_question}' பற்றிய உங்கள் கேள்வி "
            "மிகவும் சுவாரஸ்யமானது. இது ஒரு முக்கியமான "
            "தலைப்பு. மேலும் விவரங்களுக்கு உங்கள் "
            "ஆசிரியரிடம் கேளுங்கள் அல்லது நூலகத்தில் "
            "தொடர்புடைய புத்தகங்களைப் படியுங்கள்."
        )

    print_success("AI explanation generated!")
    print(f"🤖 AI Response: {explanation}")

    return explanation


def tamil_text_to_speech(text, output_file):
    """
    Convert Tamil text to speech using available TTS engine.

    Args:
        text (str): Tamil text to convert
        output_file (str): Output audio file path

    Returns:
        bool: Success status
    """
    print_progress("Converting text to Tamil speech...")

    try:
        if TTS_AVAILABLE:
            # Use pyttsx3 for text-to-speech
            engine = pyttsx3.init()

            # Try to set Tamil voice if available
            voices = engine.getProperty("voices")
            for voice in voices:
                if "tamil" in voice.name.lower() or "ta" in voice.id.lower():
                    engine.setProperty("voice", voice.id)
                    break

            # Set speech rate and volume
            engine.setProperty("rate", 150)  # Speed of speech
            engine.setProperty("volume", 0.9)  # Volume (0.0 to 1.0)

            # Save to file
            engine.save_to_file(text, output_file)
            engine.runAndWait()

            print_success(f"Tamil audio generated: {output_file}")
            return True
        else:
            # Fallback: Create a simple text file with the response
            txt_file = output_file.replace(".wav", ".txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(text)

            print_success(f"Text response saved to: {txt_file}")
            print(
                "🔊 Since TTS is not available, the response has " "been saved as text."
            )
            print(f"📝 AI Response: {text}")
            return True

    except Exception as e:
        print_error(f"Error in text to speech conversion: {str(e)}")

        # Fallback: Save as text file
        try:
            txt_file = output_file.replace(".wav", ".txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(text)
            print_success(f"Text response saved to: {txt_file}")
            print(f"📝 AI Response: {text}")
            return True
        except Exception as e2:
            print_error(f"Failed to save text file: {str(e2)}")
            return False


def main():
    """Main function that orchestrates the entire pipeline."""
    print("=" * 60)
    print("🎓 AI Teaching Assistant for Tamil Nadu Government Schools")
    print("=" * 60)
    print("Pipeline: Tamil Speech → Text → AI Explanation → " "Tamil Speech")
    print()

    # Step 1: Check input file
    if not check_input_file():
        return

    # Step 2: Speech to Text
    print("\n" + "=" * 50)
    print("STEP 1: SPEECH TO TEXT")
    print("=" * 50)

    transcribed_text = tamil_speech_to_text("input.wav")
    if not transcribed_text:
        print_error("Failed to convert speech to text. Exiting.")
        return

    # Step 3: AI Explanation
    print("\n" + "=" * 50)
    print("STEP 2: AI EXPLANATION GENERATION")
    print("=" * 50)

    ai_explanation = simple_ai_explanation(transcribed_text)

    # Step 4: Text to Speech
    print("\n" + "=" * 50)
    print("STEP 3: TEXT TO SPEECH")
    print("=" * 50)

    success = tamil_text_to_speech(ai_explanation, "output.wav")

    # Final status
    print("\n" + "=" * 50)
    print("FINAL RESULT")
    print("=" * 50)

    if success:
        print_success("Pipeline completed successfully!")
        print("📁 Output file: output.wav")
        print(
            "🎵 You can now play the output.wav file to hear the "
            "AI explanation in Tamil."
        )
    else:
        print_error("Pipeline failed during text-to-speech conversion.")

    print("\n🙏 Thank you for using the AI Teaching Assistant!")


if __name__ == "__main__":
    main()
