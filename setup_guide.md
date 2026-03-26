# ⚡ QUICK START

## 🚀 Run in 30 Seconds

### Step 1:
```powershell
python agent.py dev
```

### Step 2 (New terminal):
```powershell
python pdf_server.py
```

### Step 3:
Open: http://localhost:8000

Click "Connect to Assistant" → Start talking!

---

## 🔄 Token Expired?

```powershell
python generate_token.py
```
Update token in `config.js` → Refresh browser

---

## 🛠️ If you see `model_not_found` (404)

Set a supported Cerebras model before Step 1:

```powershell
$env:CEREBRAS_MODEL="llama-3.1-8b"
python agent.py dev
```

If your account supports another model, replace the value accordingly.

---

## 📖 Full Instructions

See `HOW_TO_RUN.md` for detailed setup and troubleshooting.
