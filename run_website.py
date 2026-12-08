#!/usr/bin/env python3
"""
தமிழ்நாடு அரசுப் பள்ளி AI கற்பித்தல் உதவியாளர் - வெப்சைட் தொடக்கி
Tamil Nadu Government School AI Teaching Assistant - Website Launcher
"""

import sys
import os

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_modules = [
        'flask', 'whisper', 'torch', 'numpy', 
        'librosa', 'soundfile', 'pyttsx3'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        print("❌ Missing required modules:")
        for module in missing_modules:
            print(f"   - {module}")
        print("\n🔧 Install missing modules with:")
        print(f"   py -m pip install {' '.join(missing_modules)}")
        return False
    
    return True

def main():
    print("🎓 தமிழ்நாடு அரசுப் பள்ளி AI கற்பித்தல் உதவியாளர்")
    print("   Tamil Nadu Government School AI Teaching Assistant")
    print("=" * 60)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    if not check_dependencies():
        print("\n❌ Please install missing dependencies first.")
        return
    
    print("✅ All dependencies found!")
    
    # Import and run the Flask app
    try:
        from app import app, load_whisper_model
        
        print("🔄 Loading AI models (this may take a moment)...")
        load_whisper_model()
        
        print("✅ AI models loaded successfully!")
        print("\n🌐 Starting web server...")
        print("📱 Open your browser and go to: http://localhost:5000")
        print("🎯 Ready to help Tamil Nadu students learn!")
        print("\n⚠️  Press Ctrl+C to stop the server")
        print("-" * 60)
        
        # Run the Flask app
        app.run(debug=False, host='0.0.0.0', port=5000)
        
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Thank you for using Tamil AI Teaching Assistant!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        print("💡 Try running: py app.py")

if __name__ == "__main__":
    main()