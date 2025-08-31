import tempfile
import os
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
import playsound  

# ------------------------
# Speech-to-Text (from file) with auto-conversion
# ------------------------
def speech_to_text_from_file(file_path: str) -> str:
    try:
        # Always convert input file to WAV (PCM)
        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        audio = AudioSegment.from_file(file_path)  # auto detects format (mp3, m4a, wav, etc.)
        audio = audio.set_channels(1).set_frame_rate(16000)  # ensure mono + 16kHz PCM
        audio.export(tmp_wav.name, format="wav")

        # Recognize speech
        recognizer = sr.Recognizer()
        with sr.AudioFile(tmp_wav.name) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except Exception as e:
        return f"Audio processing failed: {e}"

# ------------------------
# Speech-to-Text (from mic)
# ------------------------
def speech_to_text_from_mic(timeout=5, phrase_time_limit=8) -> str:
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
    try:
        return r.recognize_google(audio)
    except sr.UnknownValueError:
        return "Sorry, I could not understand."
    except sr.RequestError:
        return "Speech service unavailable."

# ------------------------
# Text-to-Speech
# ------------------------
def text_to_speech(text: str, lang="en") -> str:
    tts = gTTS(text=text, lang=lang)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_file.name)
    return tmp_file.name

# ------------------------
# For uploaded audio file transcription
# ------------------------
transcribe_audio = speech_to_text_from_file

# ------------------------
# For single question recording
# ------------------------
def record_single_question():
    return speech_to_text_from_mic()

# ------------------------
# Voice Query Processing
# ------------------------
def process_voice_query(file_path: str, generate_fn=None):
    """
    Input: MP3/WAV/FLAC/M4A audio file with a spoken query
    Output: (text_response, audio_file_path)
    """
    # Step 1: Convert speech → text
    user_query = speech_to_text_from_file(file_path)
    print(f"🧑 You (STT): {user_query}")

    if not user_query or "failed" in user_query.lower():
        return "Speech-to-text failed.", None

    # Step 2: Process query via chatbot
    if generate_fn:
        bot_reply = generate_fn(user_query)
    else:
        bot_reply = f"I'm just echoing: {user_query}"

    print(f"🤖 Bot (Text): {bot_reply}")

    # Step 3: Convert bot reply → speech
    mp3_file = text_to_speech(bot_reply)
    playsound.playsound(mp3_file)

    return bot_reply, mp3_file
