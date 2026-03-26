#!/usr/bin/env python3
"""
Simple LiveKit Token Generator for Healthcare Voice Agent

This script generates a LiveKit access token for your web client to connect
to your healthcare voice agent.

Usage:
    python generate_token.py

Make sure to update the credentials below with your actual LiveKit details.
"""

from livekit import api
import os
from datetime import datetime, timedelta

# =============================================================================
# CONFIGURATION - UPDATE THESE WITH YOUR ACTUAL CREDENTIALS
# =============================================================================

# Option 1: LiveKit Cloud (recommended)
# Get these from: https://cloud.livekit.io → Your Project → Settings
LIVEKIT_API_KEY = "APIHDEYZ5k3euDU"
LIVEKIT_API_SECRET = "tGdC4G6PF71XakvTORp1fQFeTaoM0tW0obReK5BVpBOA"
LIVEKIT_SERVER_URL = "wss://sales-3c79w8j7.livekit.cloud"

# Option 2: Local Development (if running LiveKit locally)
# LIVEKIT_API_KEY = "devkey"
# LIVEKIT_API_SECRET = "secret"
# LIVEKIT_SERVER_URL = "ws://localhost:7880"

# Room and participant settings
ROOM_NAME = "healthcare-assistant"
PARTICIPANT_IDENTITY = "web-client"
PARTICIPANT_NAME = "Healthcare Web Client"

# Token expiration (1 hour for security)
TOKEN_EXPIRATION_HOURS = 1

# =============================================================================
# TOKEN GENERATION
# =============================================================================

def generate_livekit_token():
    """
    Generate a LiveKit access token for the healthcare voice agent.
    
    Returns:
        tuple: (token, server_url, room_name)
    """
    try:
        # Create access token
        token = (
            api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
            .with_identity(PARTICIPANT_IDENTITY)
            .with_name(PARTICIPANT_NAME)
            .with_grants(api.VideoGrants(
                room_join=True,
                room=ROOM_NAME,
                can_publish=True,      # Allow sending audio
                can_subscribe=True,    # Allow receiving audio
                can_publish_data=True  # Allow sending data messages
            ))
            .with_ttl(timedelta(hours=TOKEN_EXPIRATION_HOURS))
            .to_jwt()
        )
        
        return token, LIVEKIT_SERVER_URL, ROOM_NAME
        
    except Exception as e:
        print(f"❌ Error generating token: {e}")
        return None, None, None

def print_config_for_web():
    """Print the configuration that should be used in config.js"""
    token, server_url, room_name = generate_livekit_token()
    
    if not token:
        print("❌ Failed to generate token. Please check your credentials.")
        return
    
    print("=" * 60)
    print("🎉 LIVEKIT CONFIGURATION FOR YOUR WEB INTERFACE")
    print("=" * 60)
    print()
    print("Copy this configuration to your config.js file:")
    print()
    print("const LIVEKIT_CONFIG = {")
    print(f'    serverUrl: "{server_url}",')
    print(f'    roomName: "{room_name}",')
    print(f'    token: "{token}",')
    print("    // ... rest of your config")
    print("};")
    print()
    print("=" * 60)
    print("📋 CONNECTION DETAILS")
    print("=" * 60)
    print(f"Server URL: {server_url}")
    print(f"Room Name: {room_name}")
    print(f"Participant: {PARTICIPANT_IDENTITY}")
    print(f"Token Expires: {TOKEN_EXPIRATION_HOURS} hours")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("=" * 60)
    print("🚀 NEXT STEPS")
    print("=" * 60)
    print("1. Update config.js with the token above")
    print("2. Start your healthcare agent: python agent.py")
    print("3. Start web server: python -m http.server 8000")
    print("4. Open: http://localhost:8000")
    print("5. Click 'Connect to Assistant'")
    print()

def validate_credentials():
    """Validate that credentials are set up correctly"""
    issues = []
    
    if LIVEKIT_API_KEY == "your-api-key-here":
        issues.append("❌ API Key not set - please update LIVEKIT_API_KEY")
    
    if LIVEKIT_API_SECRET == "your-api-secret-here":
        issues.append("❌ API Secret not set - please update LIVEKIT_API_SECRET")
    
    if LIVEKIT_SERVER_URL == "wss://your-project.livekit.cloud":
        issues.append("❌ Server URL not set - please update LIVEKIT_SERVER_URL")
    
    if issues:
        print("⚠️  CONFIGURATION ISSUES FOUND:")
        for issue in issues:
            print(f"   {issue}")
        print()
        print("📖 To get your credentials:")
        print("   1. Go to https://cloud.livekit.io")
        print("   2. Create a project")
        print("   3. Go to Settings → Keys")
        print("   4. Copy your API Key and Secret")
        print("   5. Copy your WebSocket URL")
        print("   6. Update this script with your credentials")
        print()
        return False
    
    return True

if __name__ == "__main__":
    print("🏥 Healthcare Voice Agent - Token Generator")
    print("=" * 50)
    print()
    
    # Validate credentials first
    if not validate_credentials():
        exit(1)
    
    # Generate and display token
    print("🔑 Generating LiveKit token...")
    print()
    
    print_config_for_web()
    
    print("✅ Token generated successfully!")
    print()
    print("💡 TIP: Tokens expire after 1 hour for security.")
    print("   Run this script again to generate a new token when needed.")

