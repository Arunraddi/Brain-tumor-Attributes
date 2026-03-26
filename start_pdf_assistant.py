# LiveKit Server URL and Token Setup Guide

## 🔍 Where to Find Your Server URL and Token

### Option 1: Using LiveKit Cloud (Recommended for Quick Start)

1. **Sign up for LiveKit Cloud**:
   - Go to [https://cloud.livekit.io](https://cloud.livekit.io)
   - Create a free account
   - Create a new project

2. **Get Your Server URL**:
   - In your LiveKit Cloud dashboard
   - Go to "Project Settings"
   - Copy the "WebSocket URL" (looks like: `wss://your-project.livekit.cloud`)

3. **Get Your API Keys**:
   - In "Project Settings" → "Keys"
   - Copy your "API Key" and "API Secret"

### Option 2: Self-Hosted LiveKit Server

If you want to run your own server:

1. **Install LiveKit Server**:
   ```bash
   # Using Docker (recommended)
   docker run --rm -p 7880:7880 -p 7881:7881 -p 7882:7882/udp livekit/livekit-server --dev
   ```

2. **Your Server URL will be**:
   ```
   ws://localhost:7880  # For local development
   ws://your-domain.com:7880  # For production
   ```

3. **Get API Keys**:
   - Default keys for development: `devkey` / `secret`
   - For production, generate secure keys

## 🔑 How to Generate Tokens

### Method 1: Simple Token Generator (for testing)

Create a file called `generate_token.py`:

```python
from livekit import api
import os

# Your LiveKit credentials
API_KEY = "your-api-key-here"
API_SECRET = "your-api-secret-here"
SERVER_URL = "wss://your-server-url"

def generate_token(room_name="healthcare-assistant", identity="web-client"):
    token = (
        api.AccessToken(API_KEY, API_SECRET)
        .with_identity(identity)
        .with_name("Healthcare Web Client")
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True
        ))
        .to_jwt()
    )
    return token

if __name__ == "__main__":
    token = generate_token()
    print(f"Server URL: {SERVER_URL}")
    print(f"Token: {token}")
    print(f"Room: healthcare-assistant")
```

### Method 2: Token Server (for production)

Create `token_server.py`:

```python
from flask import Flask, request, jsonify
from livekit import api
import os
from datetime import datetime, timedelta

app = Flask(__name__)

# Set your LiveKit credentials
LIVEKIT_API_KEY = os.getenv('LIVEKIT_API_KEY', 'your-api-key')
LIVEKIT_API_SECRET = os.getenv('LIVEKIT_API_SECRET', 'your-api-secret')
LIVEKIT_SERVER_URL = os.getenv('LIVEKIT_SERVER_URL', 'wss://your-server-url')

@app.route('/health')
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})

@app.route('/generate-token', methods=['POST'])
def generate_token():
    try:
        data = request.json or {}
        room_name = data.get('room_name', 'healthcare-assistant')
        identity = data.get('identity', 'web-client')
        
        # Generate token with 1 hour expiration
        token = (
            api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
            .with_identity(identity)
            .with_name("Healthcare Web Client")
            .with_grants(api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True
            ))
            .with_ttl(timedelta(hours=1))
            .to_jwt()
        )
        
        return jsonify({
            "token": token,
            "server_url": LIVEKIT_SERVER_URL,
            "room_name": room_name,
            "expires_in": 3600
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print(f"Token server starting...")
    print(f"Server URL: {LIVEKIT_SERVER_URL}")
    print(f"API Key: {LIVEKIT_API_KEY[:10]}...")
    app.run(host='0.0.0.0', port=5000, debug=True)
```

## 🚀 Quick Setup Steps

### Step 1: Get Your Credentials

**For LiveKit Cloud:**
1. Go to [cloud.livekit.io](https://cloud.livekit.io)
2. Create project → Get WebSocket URL and API keys

**For Local Development:**
- Server URL: `ws://localhost:7880`
- API Key: `devkey`
- API Secret: `secret`

### Step 2: Update Your Config

Edit `config.js`:

```javascript
const LIVEKIT_CONFIG = {
    // Replace with your actual server URL
    serverUrl: 'wss://your-project.livekit.cloud',  // or ws://localhost:7880
    
    roomName: 'healthcare-assistant',
    
    // You'll generate this token (see below)
    token: 'your-generated-token-here',
    
    // ... rest of config
};
```

### Step 3: Generate a Token

**Option A: Quick Test Token**
```python
# Run this Python script
python generate_token.py
```

**Option B: Use Token Server**
```python
# Start token server
python token_server.py

# Then make a POST request to get token
curl -X POST http://localhost:5000/generate-token \
  -H "Content-Type: application/json" \
  -d '{"room_name": "healthcare-assistant", "identity": "web-client"}'
```

### Step 4: Test Your Setup

1. Start your healthcare agent: `python agent.py`
2. Start web server: `python -m http.server 8000`
3. Open: `http://localhost:8000`
4. Click "Connect to Assistant"

## 🔧 Environment Variables (Recommended)

Create a `.env` file:

```env
LIVEKIT_API_KEY=your-api-key-here
LIVEKIT_API_SECRET=your-api-secret-here
LIVEKIT_SERVER_URL=wss://your-server-url
```

Then use in your code:
```python
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('LIVEKIT_API_KEY')
API_SECRET = os.getenv('LIVEKIT_API_SECRET')
SERVER_URL = os.getenv('LIVEKIT_SERVER_URL')
```

## 🚨 Common Issues

**"Connection failed"**
- Check server URL format (should start with `ws://` or `wss://`)
- Verify your agent is running
- Check firewall settings

**"Invalid token"**
- Token might be expired (default: 1 hour)
- Check API key/secret are correct
- Regenerate token

**"Room not found"**
- Make sure your agent creates the room
- Check room name matches in config

## 📞 Need Help?

1. **LiveKit Cloud**: Check your dashboard for connection details
2. **Local Setup**: Use `ws://localhost:7880` with `devkey`/`secret`
3. **Token Issues**: Regenerate token with correct credentials
4. **Agent Connection**: Ensure your `agent.py` is running and connected

---

**Quick Start Command:**
```bash
# 1. Get LiveKit Cloud credentials
# 2. Update config.js with your server URL
# 3. Generate token with generate_token.py
# 4. Start agent: python agent.py
# 5. Start web: python -m http.server 8000
```
