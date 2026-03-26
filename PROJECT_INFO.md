# Clinical Report Assistant - PDF Analysis

## Overview

The Clinical Report Assistant has been enhanced to analyze and discuss clinical reports uploaded as PDF files. Instead of using JSON files for context, you can now upload PDF clinical reports and have the voice agent analyze and discuss them with you.

## New Features

### 📄 PDF Upload Interface
- **Drag & Drop**: Simply drag PDF files onto the upload area
- **Click to Browse**: Click the upload area to select files from your computer
- **Multiple Files**: Upload multiple clinical reports at once
- **File Management**: View, manage, and delete uploaded reports

### 🎯 Clinical Report Analysis
- **Lab Results**: Analyze and explain laboratory values and ranges
- **Imaging Reports**: Interpret X-rays, MRIs, CT scans, and other imaging
- **Diagnostic Reports**: Discuss findings and diagnostic information
- **Treatment Plans**: Explain treatment recommendations and follow-up care
- **Medical Terminology**: Translate complex medical terms into understandable language

### 🗣️ Voice Interaction
- **Natural Conversation**: Discuss your reports through voice interaction
- **Specific Questions**: Ask about particular findings or values
- **Contextual Responses**: Get explanations based on your specific reports
- **Follow-up Questions**: Deep dive into any aspect of your clinical data

## How to Use

### 1. Upload Clinical Reports
1. Open the web interface at `http://localhost:8000`
2. Drag and drop your PDF clinical reports onto the upload area
3. Or click "Choose PDF Files" to browse and select files
4. Wait for the upload to complete (you'll see a success message)

### 2. Connect to Voice Assistant
1. Click "Connect to Assistant" to start the voice session
2. The assistant will greet you and ask what you'd like to discuss about your reports
3. You can ask questions like:
   - "What do my lab results mean?"
   - "Are there any concerning values in my blood work?"
   - "Can you explain my MRI findings?"
   - "What should I do about these results?"

### 3. Quick Actions
Use the quick action buttons for common questions:
- **Lab Results**: "Can you help me understand my lab results and what they mean?"
- **Report Analysis**: "What do the findings in my clinical report indicate about my health?"
- **Urgent Findings**: "Are there any concerning values or findings in my reports that need immediate attention?"
- **Health Recommendations**: "Based on my clinical reports, what lifestyle recommendations would be helpful?"

## Supported File Types

- **PDF Files Only**: The system currently supports PDF clinical reports
- **File Size Limit**: Maximum 50MB per file
- **Multiple Files**: You can upload multiple reports for comprehensive analysis

## Technical Details

### File Storage
- PDFs are stored in the `context/` directory
- Files are processed and their text content is extracted
- The extracted text is used as context for the AI assistant

### Security
- Files are validated for type and size
- Secure filename handling prevents path traversal attacks
- HIPAA-compliant handling of medical information

### AI Processing
- PDF text is extracted using PyPDF2
- Content is processed by the Cerebras LLM model
- Responses are optimized for voice interaction

## Setup Instructions

### 1. Install Dependencies
```bash
pip install flask flask-cors PyPDF2
```

### 2. Start the PDF Server
```bash
python pdf_server.py
```

### 3. Start the Voice Agent
```bash
python agent.py
```

### 4. Access the Interface
Open your browser and go to `http://localhost:8000`

## API Endpoints

The PDF server provides the following endpoints:

- `POST /upload-pdf` - Upload a PDF file
- `POST /delete-pdf` - Delete a PDF file
- `GET /list-pdfs` - List all uploaded PDF files
- `GET /health` - Health check endpoint

## Example Usage Scenarios

### Scenario 1: Lab Results Analysis
1. Upload your latest blood work PDF
2. Connect to the voice assistant
3. Ask: "What do my cholesterol levels mean?"
4. Get detailed explanations of your values and normal ranges

### Scenario 2: Imaging Report Review
1. Upload your MRI or X-ray report
2. Connect to the voice assistant
3. Ask: "Can you explain what the radiologist found?"
4. Get plain-language explanations of medical findings

### Scenario 3: Comprehensive Health Review
1. Upload multiple reports (lab work, imaging, specialist reports)
2. Connect to the voice assistant
3. Ask: "Give me an overall summary of my health based on these reports"
4. Get a comprehensive analysis across all your clinical data

## Troubleshooting

### Upload Issues
- **File too large**: Ensure PDFs are under 50MB
- **Invalid file type**: Only PDF files are supported
- **Upload fails**: Check your internet connection and try again

### Voice Connection Issues
- **Microphone permission**: Allow microphone access in your browser
- **Connection failed**: Ensure the voice agent is running (`python agent.py`)
- **No response**: Check that PDFs are uploaded and processed

### PDF Processing Issues
- **Text extraction fails**: Some PDFs with images may not extract text properly
- **Empty content**: Try converting the PDF to text format first
- **Encoding issues**: Ensure PDFs are not password-protected

## Privacy and Security

- **Local Processing**: All PDF processing happens locally on your machine
- **No Cloud Storage**: Files are not uploaded to external servers
- **HIPAA Compliance**: Designed with healthcare privacy in mind
- **Secure Deletion**: Files are permanently deleted when removed

## Future Enhancements

- Support for additional file formats (DOCX, TXT)
- OCR processing for image-based PDFs
- Report comparison and trend analysis
- Integration with electronic health records
- Multi-language support for international reports

## Support

For technical issues or questions:
1. Check the console logs for error messages
2. Ensure all dependencies are installed
3. Verify that the voice agent is running
4. Check that PDFs are properly formatted and not corrupted

---

**Important Medical Disclaimer**: This assistant provides analysis of uploaded clinical reports only and is not a substitute for professional medical advice. Always consult with a qualified healthcare provider for medical concerns.
