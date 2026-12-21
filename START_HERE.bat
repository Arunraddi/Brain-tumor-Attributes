# Healthcare Voice Agent - Web Interface

A modern web interface for your healthcare voice agent built with LiveKit, featuring real-time voice communication and a beautiful, responsive design.

## 🏥 Features

- **Real-time Voice Communication**: Connect to your healthcare AI agent via LiveKit
- **Modern UI/UX**: Beautiful, responsive design with healthcare theme
- **Quick Actions**: Pre-defined prompts for common healthcare needs
- **Audio Controls**: Adjustable microphone and speaker volume
- **Connection Status**: Real-time connection monitoring
- **Mobile Responsive**: Works perfectly on desktop and mobile devices
- **HIPAA Compliant Design**: Built with healthcare privacy in mind

## 🚀 Quick Start

### 1. Setup Your LiveKit Server

First, you need a LiveKit server running your healthcare agent. Make sure your `agent.py` is running and accessible.

### 2. Configure the Web Interface

1. **Update `config.js`** with your LiveKit server details:
   ```javascript
   const LIVEKIT_CONFIG = {
       serverUrl: 'wss://your-livekit-server.com',
       roomName: 'healthcare-assistant',
       token: 'your-livekit-token-here'
   };
   ```

2. **Generate a LiveKit Token** (you'll need to implement this server-side):
   ```python
   from livekit import api
   
   # Generate token for web client
   token = api.AccessToken(api_key, api_secret)
   token.with_identity("web-client")
   token.with_name("Healthcare Web Client")
   token.with_grants(api.VideoGrants(
       room_join=True,
       room="healthcare-assistant"
   ))
   ```

### 3. Serve the Web Files

You can serve the web files using any static file server:

**Option 1: Python Simple Server**
```bash
python -m http.server 8000
```

**Option 2: Node.js http-server**
```bash
npx http-server -p 8000
```

**Option 3: Live Server (VS Code Extension)**
- Install "Live Server" extension
- Right-click on `index.html` and select "Open with Live Server"

### 4. Access the Interface

Open your browser and navigate to:
```
http://localhost:8000
```

## 📁 File Structure

```
├── index.html          # Main HTML structure
├── styles.css          # Modern CSS styling
├── app.js             # JavaScript application logic
├── config.js          # LiveKit configuration
├── agent.py           # Your healthcare voice agent (backend)
├── context/
│   └── healthcare_info.json  # Healthcare context data
└── README.md          # This file
```

## 🔧 Configuration

### LiveKit Configuration (`config.js`)

```javascript
const LIVEKIT_CONFIG = {
    serverUrl: 'wss://your-server.com',    // Your LiveKit server URL
    roomName: 'healthcare-assistant',      // Room name
    token: 'your-token',                   // Authentication token
    audio: {
        echoCancellation: true,            // Audio quality settings
        noiseSuppression: true,
        autoGainControl: true
    }
};
```

### Healthcare Configuration

The `HEALTHCARE_CONFIG` object contains:
- Quick action prompts
- Emergency information
- Medical disclaimers

## 🎨 Customization

### Styling
- Modify `styles.css` to change colors, fonts, or layout
- The design uses CSS custom properties for easy theming
- Healthcare theme colors: Blue (#3498db), Green (#27ae60), Red (#e74c3c)

### Functionality
- Add new quick actions in `config.js`
- Modify voice interaction logic in `app.js`
- Update healthcare context in `context/healthcare_info.json`

## 🔒 Security & Compliance

### HIPAA Considerations
- The web interface doesn't store any health information
- All voice data is processed in real-time
- Ensure your LiveKit server has proper encryption
- Implement proper token generation and validation

### Production Deployment
1. **Use HTTPS**: Always serve over HTTPS in production
2. **Secure Token Generation**: Implement server-side token generation
3. **Environment Variables**: Store sensitive config in environment variables
4. **Access Controls**: Implement proper user authentication
5. **Audit Logging**: Log all interactions for compliance

## 🐛 Troubleshooting

### Common Issues

**"Failed to connect"**
- Check your LiveKit server URL
- Verify the token is valid and not expired
- Ensure microphone permissions are granted

**"Microphone permission denied"**
- Allow microphone access in your browser
- Check browser security settings
- Try refreshing the page

**Audio quality issues**
- Check your internet connection
- Adjust audio settings in the interface
- Ensure good microphone quality

### Browser Compatibility
- Chrome/Chromium: Full support
- Firefox: Full support
- Safari: Full support
- Edge: Full support

## 📱 Mobile Support

The interface is fully responsive and works on:
- iOS Safari
- Android Chrome
- Mobile browsers with WebRTC support

## 🔄 Integration with Your Agent

Your `agent.py` healthcare agent will automatically:
1. Receive voice input from the web interface
2. Process healthcare queries using your context
3. Respond with appropriate healthcare guidance
4. Maintain conversation flow

## 📞 Support

For issues with:
- **LiveKit**: Check [LiveKit documentation](https://docs.livekit.io/)
- **Web Interface**: Review browser console for errors
- **Healthcare Agent**: Check your Python agent logs

## 🚀 Next Steps

1. **Deploy to Production**: Set up a proper web server
2. **Add Authentication**: Implement user login system
3. **Analytics**: Add usage tracking and analytics
4. **Multi-language**: Support multiple languages
5. **Accessibility**: Enhance accessibility features

---

**Important**: This is a healthcare application. Always ensure compliance with local healthcare regulations and HIPAA requirements before deploying to production.
