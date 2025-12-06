import pyttsx3
import time

engine = pyttsx3.init()
engine.setProperty('rate', 170)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# Simulasi repetisi sampai 10
for i in range(1, 11):
    speak(f"Repetition {i}")
    print(f"Repetition {i}")
    time.sleep(0.5)  # jeda sebentar agar terdengar jelas
