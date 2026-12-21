# ✅ Healthcare Voice Agent - READY TO USE

## 🎉 System Status: WORKING

Your healthcare voice agent is fully configured and operational.

---

## 📁 Project Structure

### Core Files (Don't Delete)
- `agent.py` - AI healthcare agent (backend)
- `index.html` - Web interface
- `app.js` - Client-side JavaScript
- `styles.css` - Interface styling
- `config.js` - LiveKit configuration
- `context/healthcare_info.json` - Healthcare knowledge base

### Utility Files
- `generate_token.py` - Token generator
- `token_server.py` - Dynamic token server (optional)
- `server.py` - Development web server (optional)
- `START_HERE.bat` - One-click startup script

### Documentation
- `HOW_TO_RUN.md` - Complete setup guide
- `QUICK_START.md` - Quick reference
- `README.md` - Project overview
- `setup_guide.md` - Initial setup instructions

---

## 🚀 How to Run

### Option 1: One-Click Start
Double-click: `START_HERE.bat`

### Option 2: Manual
Terminal 1: `python agent.py dev`  
Terminal 2: `python -m http.server 8000`  
Browser: `http://localhost:8000`

---

## ⚙️ Configuration

### LiveKit Credentials (in agent.py)
- API Key: `APIHDEYZ5k3euDU`
- API Secret: `tGdC4G6PF71XakvTORp1fQFeTaoM0tW0obReK5BVpBOA`
- URL: `wss://sales-3c79w8j7.livekit.cloud`
- Room: `healthcare-assistant`

### API Keys (in agent.py)
- Cartesia: `sk_car_7aLCyPknmQY3P6djFfpyJf`
- Cerebras: `csk-e2njkt2xpm49mm8j43cd8pxdj2ej2xekwrtxx3hh9vmrejr4`

### Token Management
- Tokens expire: Every 1 hour
- Regenerate: `python generate_token.py`
- Update in: `config.js`

---

## 🔧 Maintenance

### Update Token (Every Hour)
1. Run: `python generate_token.py`
2. Copy the new token
3. Paste into `config.js`
4. Refresh browser

### Update Healthcare Info
Edit: `context/healthcare_info.json`  
Restart: `agent.py`

### Change Room Name
Update in both:
- `agent.py` - not needed (agent joins any room)
- `config.js` - `roomName` property
- `generate_token.py` - `ROOM_NAME` variable

---

## 📊 Components Status

| Component | Status | Notes |
|-----------|--------|-------|
| LiveKit Connection | ✅ Working | Cloud-based |
| Web Interface | ✅ Working | Port 8000 |
| Agent Backend | ✅ Working | Python-based |
| Speech-to-Text | ✅ Working | Cartesia STT |
| Text-to-Speech | ✅ Working | Cartesia TTS |
| LLM | ✅ Working | Cerebras (Llama 3.3 70B) |
| Healthcare Context | ✅ Loaded | 3518 characters |

---

## 💡 Tips

- Keep both terminals open while using
- Use headphones for best audio quality
- Agent responds to natural speech
- Token needs refresh after 1 hour
- Check browser console (F12) for errors

---

## 🆘 Support

**Connection Issues:**
- Regenerate token
- Check both terminals running
- Refresh browser

**Audio Issues:**
- Allow microphone permission
- Check microphone working
- Try different browser

**Agent Issues:**
- Restart `agent.py`
- Check API keys valid
- Review agent terminal output

---

## 🎯 Quick Commands

```powershell
# Start agent
python agent.py dev

# Start web server
python -m http.server 8000

# Generate new token
python generate_token.py

# Start token server (optional)
python token_server.py
```

---

## ✅ Everything is Ready!

Your healthcare voice agent is fully operational and ready to use.

Enjoy! 🏥🎤
