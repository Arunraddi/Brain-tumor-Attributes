# 🚀 MedIntel: AI Diagnostic Voice Assistant - Quick Start Guide

## ⚡ Quick Start (3 Steps)

### Step 1: Start the Agent

```powershell
python agent.py dev
```

_Keep this terminal open_

### Step 2: Start the Web Server

```powershell
python pdf_server.py
```

_Keep this terminal open_

### Step 3: Open Browser

```
http://localhost:8000
```

Click "Connect to Assistant" and start talking!

---

## 🔄 When Token Expires (After 1 Hour)

If you get a connection error after 1 hour:

```powershell
python generate_token.py
```

Then update the token in `config.js` and refresh your browser.

---

## 🛑 To Stop Everything

1. Close the browser
2. Press `Ctrl+C` in both terminal windows

---

## 💬 Test Phrases

- "Hello, can you help me?"
- "What are your clinic hours?"
- "I'd like to schedule an appointment"
- "What services do you offer?"

---

## 🔧 Troubleshooting

**Connection Failed?**

- Regenerate token: `python generate_token.py`
- Update token in `config.js`
- Refresh browser

**No Audio?**

- Allow microphone permission in browser
- Check microphone is working
- Use headphones for better quality

**Agent Not Responding?**

- Check both terminals are still running
- Refresh browser and reconnect

---

## 📝 Configuration

**Your LiveKit Setup:**

- URL: `wss://sales-3c79w8j7.livekit.cloud`
- Room: `healthcare-assistant`
- API keys configured in `agent.py`

**Tokens expire:** Every 1 hour (for security)

---

## ✅ Everything Working?

If you see "Connected to healthcare assistant" and the agent greets you, you're all set!

Enjoy your AI healthcare assistant! 🏥
