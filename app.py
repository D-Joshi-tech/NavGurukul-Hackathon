import streamlit as st
from PIL import Image
import pytesseract
import whisper
import tempfile
import os
import ollama
import sounddevice as sd
import scipy.io.wavfile as wav

# -------------------------------
# TESSERACT CONFIG
# -------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI Project Interviewer",
    layout="centered"
)

# -------------------------------
# LOAD WHISPER MODEL
# -------------------------------
@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

whisper_model = load_whisper()

# -------------------------------
# SYSTEM PROMPT
# -------------------------------
SYSTEM_PROMPT = """
You are an AI technical interviewer.

Rules:
- Ask ONLY ONE question at a time.
- Keep questions concise (max 2 sentences).
- Wait for the candidate's answer before asking the next question.
- Ask questions based on project description, slide OCR text, and previous answers.
- Start with high-level understanding, then go deeper gradually.
"""

# -------------------------------
# OCR FUNCTION
# -------------------------------
def extract_text_from_image(image_file):
    try:
        image = Image.open(image_file)
        text = pytesseract.image_to_string(image)
        return text.strip()
    except:
        return ""

# -------------------------------
# AUDIO RECORDING FUNCTION
# -------------------------------
def record_audio(duration=10, sample_rate=16000):
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )
    sd.wait()
    temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_wav.name, sample_rate, recording)
    return temp_wav.name

# -------------------------------
# WHISPER TRANSCRIPTION
# -------------------------------
def transcribe_audio(audio_file):
    if hasattr(audio_file, "read"):  # uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name
    else:  # file path from live recording
        tmp_path = audio_file

    result = whisper_model.transcribe(tmp_path)
    if hasattr(audio_file, "read"):
        os.remove(tmp_path)
    return result["text"].strip()

# -------------------------------
# LLM QUESTION GENERATOR
# -------------------------------
def generate_question(context):
    response = ollama.chat(
        model="mistral",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context}
        ]
    )
    return response["message"]["content"].strip()

# -------------------------------
# SESSION STATE INITIALIZATION
# -------------------------------
if "conversation" not in st.session_state:
    st.session_state.conversation = []

if "started" not in st.session_state:
    st.session_state.started = False

if "candidate_answer" not in st.session_state:
    st.session_state.candidate_answer = ""

# -------------------------------
# UI HEADER
# -------------------------------
st.title("🤖 AI-Driven Automated Interviewer")
st.write("Project presentation → AI interview → adaptive questions")

# -------------------------------
# SLIDE / IMAGE UPLOAD
# -------------------------------
st.subheader("📄 Upload Project Slide / Screenshot (Optional)")
uploaded_image = st.file_uploader(
    "Upload a slide, diagram, or code screenshot",
    type=["png", "jpg", "jpeg"]
)

ocr_text = ""
if uploaded_image:
    st.image(uploaded_image, caption="Uploaded Slide", use_column_width=True)
    ocr_text = extract_text_from_image(uploaded_image)
    if ocr_text:
        st.text_area("🧠 Extracted Text (OCR)", ocr_text, height=150)

# -------------------------------
# START INTERVIEW
# -------------------------------
if st.button("🎤 Start Interview") and not st.session_state.started:
    base_context = (
        f"Project slide content:\n{ocr_text}"
        if ocr_text else
        "Student has started presenting their project."
    )
    first_question = generate_question(base_context)
    st.session_state.conversation.append(("AI", first_question))
    st.session_state.started = True

# -------------------------------
# DISPLAY CONVERSATION
# -------------------------------
st.subheader("💬 Interview Conversation")
for speaker, text in st.session_state.conversation:
    if speaker == "AI":
        st.markdown(f"**🤖 AI:** {text}")
    else:
        st.markdown(f"**🧑 Candidate:** {text}")

# -------------------------------
# CANDIDATE ANSWER INPUT
# -------------------------------
if st.session_state.started:
    st.subheader("🎙 Candidate Answer")
    answer_mode = st.radio(
        "Answer input method:",
        ["🎙 Live Mic Recording (Recommended)", "Type (Safe Demo Mode)", "Upload Audio (Whisper STT)"]
    )

    # ---------------------------
    # LIVE MIC RECORDING
    # ---------------------------
    if answer_mode == "🎙 Live Mic Recording (Recommended)":
        duration = st.slider("Recording duration (seconds)", 5, 30, 10)
        if st.button("🎤 Start Recording"):
            with st.spinner("Recording... Speak now"):
                audio_path = record_audio(duration)
                st.session_state.candidate_answer = transcribe_audio(audio_path)
                st.success("Recording completed")

        st.text_area("📝 Transcribed Answer", st.session_state.candidate_answer, height=120)

    # ---------------------------
    # TYPING ANSWER
    # ---------------------------
    elif answer_mode == "Type (Safe Demo Mode)":
        st.session_state.candidate_answer = st.text_area(
            "Type your answer (simulating spoken response)",
            height=120
        )

    # ---------------------------
    # UPLOAD AUDIO ANSWER
    # ---------------------------
    else:
        audio_file = st.file_uploader(
            "Upload recorded audio answer (.wav/.mp3)",
            type=["wav", "mp3"]
        )
        if audio_file:
            with st.spinner("Transcribing audio..."):
                st.session_state.candidate_answer = transcribe_audio(audio_file)
                st.success("Transcription complete")
                st.text_area("📝 Transcribed Answer", st.session_state.candidate_answer, height=120)

    # ---------------------------
    # SUBMIT ANSWER
    # ---------------------------
    if st.button("Submit Answer") and st.session_state.candidate_answer.strip():
        st.session_state.conversation.append(("Candidate", st.session_state.candidate_answer))
        full_context = "\n".join(
            [f"{s}: {t}" for s, t in st.session_state.conversation]
        )
        next_question = generate_question(full_context)
        st.session_state.conversation.append(("AI", next_question))
        st.session_state.candidate_answer = ""  # clear after submission


# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.caption(
    "MVP Demo — STT (Whisper) + OCR (Tesseract) + LLM Interview Agent. "
    "Screen sharing replaced with slide upload for demo stability."
)
