import pyttsx3
import threading

class TextToSpeech:
    def __init__(self):
        # We don't initialize a persistent engine here to avoid threading conflicts
        pass
        
    def speak(self, text):
        def _speak():
            try:
                # Initialize a new engine instance for this thread
                # This prevents 'run loop already started' errors in pyttsx3
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"TTS Error: {e}")
        
        # Daemon thread ensures it doesn't block program exit
        t = threading.Thread(target=_speak)
        t.daemon = True
        t.start()
