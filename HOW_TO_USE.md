# How to Use Your Tamil AI Teaching Assistant

## Quick Start Guide

You have **3 ways** to use your Tamil AI Teaching Assistant:

---

## Option 1: Demo Mode (No Audio Needed) ⚡ EASIEST

Perfect for testing without any audio files or microphone.

```bash
py create_demo.py
```

**What it does:**

- Simulates the entire workflow
- Shows how the AI processes Tamil questions
- Creates `demo_output.txt` with results
- No recording or audio files needed

---

## Option 2: Live Recording Mode 🎤 RECOMMENDED

Records audio directly from your microphone.

```bash
# First, test your microphone
py test_live_recording.py

# Then run the live version
py tamil_ai_teacher_live.py
```

**What it does:**

1. Asks how long to record (default: 5 seconds)
2. Records your Tamil question from the microphone
3. Converts speech to text using Whisper AI
4. Generates a Tamil explanation
5. Converts the explanation to speech
6. Saves the response as `output.wav`

**Requirements:**

- Working microphone
- Speak clearly in Tamil
- Quiet environment (less background noise)

---

## Option 3: Pre-recorded Audio Mode 📁

Use a pre-recorded audio file.

```bash
# Create a test audio file
py create_test_audio.py

# Or place your own audio file as 'input.wav'
# Then run:
py tamil_ai_teacher.py
```

**What it does:**

- Reads `input.wav` file
- Processes it through the AI pipeline
- Generates `output.wav` with the response

**Requirements:**

- Audio file named `input.wav` in the project folder
- WAV format (16kHz recommended)
- Contains a Tamil question

---

## What Questions Can You Ask?

The AI currently understands these Tamil topics:

### Mathematics (கணிதம்)

- கணிதம் என்றால் என்ன? (What is mathematics?)
- கூட்டல் என்றால் என்ன? (What is addition?)
- கழித்தல் என்றால் என்ன? (What is subtraction?)

### Science (அறிவியல்)

- அறிவியல் என்றால் என்ன? (What is science?)
- தாவரம் என்றால் என்ன? (What is a plant?)
- விலங்கு என்றால் என்ன? (What is an animal?)

### Tamil Language (தமிழ்)

- தமிழ் என்றால் என்ன? (What is Tamil?)
- எழுத்து என்றால் என்ன? (What is a letter?)

### History (வரலாறு)

- வரலாறு என்றால் என்ன? (What is history?)

### Geography (புவியியல்)

- புவியியல் என்றால் என்ன? (What is geography?)

---

## Files in Your Project

| File                       | Purpose                                  |
| -------------------------- | ---------------------------------------- |
| `tamil_ai_teacher.py`      | Original version (needs input.wav)       |
| `tamil_ai_teacher_live.py` | Live recording version (uses microphone) |
| `create_demo.py`           | Demo mode (no audio needed)              |
| `test_live_recording.py`   | Test your microphone                     |
| `create_test_audio.py`     | Create test audio file                   |
| `test_dependencies.py`     | Verify all libraries are installed       |

---

## Troubleshooting

### "Input file not found"

→ Use live recording mode or create a test audio file

### "Microphone not working"

→ Run `py test_live_recording.py` to diagnose
→ Check Windows sound settings
→ Grant microphone permissions

### "No Tamil voice available"

→ The system will save text output instead
→ You can still read the AI's response

### "Whisper model download"

→ First run downloads the model (~140MB)
→ This is normal and only happens once

---

## Tips for Best Results

1. **Speak clearly** in Tamil
2. **Reduce background noise**
3. **Use keywords** from the supported topics
4. **Record for 5-10 seconds** for longer questions
5. **Test with demo mode** first to understand the workflow

---

## What's Next?

Want to improve your system?

1. **Add more topics** - Edit the `responses` dictionary in the code
2. **Use real AI** - Integrate GPT or Gemini API
3. **Create a web interface** - Use Flask (already installed!)
4. **Support more languages** - Add English, Hindi, etc.
5. **Continuous listening** - Make it always-on like Alexa

---

## Need Help?

1. Check `LIVE_RECORDING_GUIDE.md` for detailed instructions
2. Run `py test_dependencies.py` to verify installation
3. Try demo mode first: `py create_demo.py`
4. Read the error messages - they usually tell you what's wrong

**Enjoy your Tamil AI Teaching Assistant! 🎓**
