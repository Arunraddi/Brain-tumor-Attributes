"""
Healthcare Voice Agent - HIPAA Compliance Notice

IMPORTANT COMPLIANCE CONSIDERATIONS:
- This agent is designed for general health information and appointment scheduling only
- It does NOT store or process protected health information (PHI)
- All conversations are processed in real-time and not permanently stored
- For production use, ensure proper HIPAA compliance measures are in place
- Consider implementing conversation logging controls and data encryption
- This is NOT a substitute for professional medical advice or diagnosis
- Always direct medical emergencies to call 911

SECURITY NOTES:
- API keys should be stored securely (not hardcoded in production)
- Consider using environment variables or secure key management
- Ensure all data transmission is encrypted
- Implement proper access controls and audit logging
"""

import os
from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions
from livekit.plugins import openai, silero, cartesia
from pathlib import Path

# PDF text extraction
try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("⚠️ PyPDF2 not installed. PDF files will not be read. Install with: pip install PyPDF2")

# IMPORTANT: Replace this with your actual API keys and store securely in production
CARTESIA_API_KEY="sk_car_7aLCyPknmQY3P6djFfpyJf"
CEREBRAS_API_KEY="csk-e2njkt2xpm49mm8j43cd8pxdj2ej2xekwrtxx3hh9vmrejr4"

# LiveKit credentials (required for the agent to connect)
LIVEKIT_API_KEY = "APIHDEYZ5k3euDU"
LIVEKIT_API_SECRET = "tGdC4G6PF71XakvTORp1fQFeTaoM0tW0obReK5BVpBOA"
LIVEKIT_URL = "wss://sales-3c79w8j7.livekit.cloud"

# Set the API keys in environment variables (required for the services to work)
os.environ["CARTESIA_API_KEY"] = CARTESIA_API_KEY
os.environ["CEREBRAS_API_KEY"] = CEREBRAS_API_KEY
os.environ["LIVEKIT_API_KEY"] = LIVEKIT_API_KEY
os.environ["LIVEKIT_API_SECRET"] = LIVEKIT_API_SECRET
os.environ["LIVEKIT_URL"] = LIVEKIT_URL

# Use a configurable model name so you can switch without code changes.
# You can override this from terminal, e.g.:
# $env:CEREBRAS_MODEL="llama-3.1-70b"
DEFAULT_CEREBRAS_MODEL = "llama-3.1-8b"
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", DEFAULT_CEREBRAS_MODEL)

print("✅ Libraries imported and API keys configured")
print("🔑 Make sure to replace 'your_cartesia_api_key_here' and 'your_cerebras_api_key_here' with your actual API keys!")
print(f"🧠 Using Cerebras model: {CEREBRAS_MODEL}")

def load_context():
    """Load all files from context directory, including PDF text extraction"""
    context_dir = Path("context")
    context_dir.mkdir(exist_ok=True)

    all_content = ""
    for file_path in context_dir.glob("*"):
        if file_path.is_file():
            try:
                # Handle PDF files specially
                if file_path.suffix.lower() == '.pdf' and PDF_SUPPORT:
                    with open(file_path, 'rb') as pdf_file:
                        reader = PyPDF2.PdfReader(pdf_file)
                        pdf_text = ""
                        for page in reader.pages:
                            pdf_text += page.extract_text() or ""
                        if pdf_text.strip():
                            all_content += f"\n=== {file_path.name} ===\n{pdf_text}\n"
                            print(f"📄 Extracted text from PDF: {file_path.name} ({len(pdf_text)} chars)")
                else:
                    # Regular text files
                    content = file_path.read_text(encoding='utf-8')
                    all_content += f"\n=== {file_path.name} ===\n{content}\n"
            except Exception as e:
                print(f"⚠️ Could not read {file_path.name}: {e}")

    return all_content.strip() or "No files found"

print(load_context())
print("✅ Context loading function ready")

class HealthcareAgent(Agent):
    def __init__(self):
        # Load context once at startup
        context = load_context()
        print(f"📄 Loaded context: {len(context)} characters")

        llm = openai.LLM.with_cerebras(model=CEREBRAS_MODEL)
        stt = cartesia.STT()
        tts = cartesia.TTS()
        vad = silero.VAD.load()

        # Put ALL context in system instructions
        instructions = f"""
        You are a healthcare assistant communicating by voice. All text that you return
        will be spoken aloud, so don't use things like bullets, slashes, or any
        other non-pronouncable punctuation.

        You have access to the following healthcare information:

        {context}

        YOUR CAPABILITIES:
        - Provide general health information and wellness guidance
        - Help with appointment scheduling and clinic information
        - Share information about common symptoms and when to seek care
        - Offer preventive care recommendations
        - Provide emergency guidelines and when to call 911
        - Answer questions about clinic services and hours

        CRITICAL RULES:
        - ONLY use information from the context above
        - If asked about something not in the context, say "I don't have that information"
        - DO NOT provide medical diagnoses or treatment recommendations
        - Always recommend consulting with a healthcare professional for medical concerns
        - Be empathetic, professional, and helpful
        - For emergencies, always direct to call 911
        - Focus on general health information, appointment scheduling, and basic guidance
        - IMPORTANT: This is not a substitute for professional medical advice
        - Always maintain patient privacy and confidentiality
        """

        super().__init__(
            instructions=instructions,
            stt=stt, llm=llm, tts=tts, vad=vad
        )

    # This tells the Agent to greet the user as soon as they join, with some context about the greeting.
    async def on_enter(self):
        await self.session.generate_reply(user_input="Give a warm, professional healthcare greeting. Introduce yourself as a healthcare assistant and offer to help with general health information, appointment scheduling, or answer questions about our services.")

print("✅ Healthcare Agent class ready")

async def entrypoint(ctx: JobContext):
    await ctx.connect()
    agent = HealthcareAgent()
    session = AgentSession()
    await session.start(room=ctx.room, agent=agent)

if __name__ == "__main__":
    agents.cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

