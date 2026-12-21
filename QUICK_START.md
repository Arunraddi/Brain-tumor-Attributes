#!/usr/bin/env python3
"""
Flask server for handling PDF uploads and file management
This provides a more robust solution for PDF handling than the basic HTTP server
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
from pathlib import Path
from werkzeug.utils import secure_filename
import shutil

app = Flask(__name__)
CORS(app)  # Enable CORS for web requests

# Configuration
UPLOAD_FOLDER = 'context'
ALLOWED_EXTENSIONS = {'pdf'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB max file size

# Ensure upload directory exists
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_file_size_mb(file_path):
    """Get file size in MB"""
    return os.path.getsize(file_path) / (1024 * 1024)

@app.route('/')
def home():
    """Serve the main HTML file"""
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('.', filename)

@app.route('/upload-pdf', methods=['POST'])
def upload_pdf():
    """Handle PDF file upload"""
    try:
        if 'pdf' not in request.files:
            return jsonify({'success': False, 'message': 'No file uploaded'}), 400
        
        file = request.files['pdf']
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'message': 'Only PDF files are allowed'}), 400
        
        # Secure the filename
        filename = secure_filename(file.filename)
        
        # Check file size
        file.seek(0, 2)  # Seek to end
        file_size = file.tell()
        file.seek(0)  # Reset to beginning
        
        if file_size > MAX_FILE_SIZE:
            return jsonify({
                'success': False, 
                'message': f'File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)}MB'
            }), 400
        
        # Save the file
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)
        
        # Get file info
        file_size_mb = get_file_size_mb(file_path)
        
        response = {
            'success': True,
            'message': f'Successfully uploaded {filename}',
            'path': file_path,
            'size': file_size,
            'size_mb': round(file_size_mb, 2)
        }
        
        print(f"✅ Uploaded: {filename} ({file_size_mb:.2f} MB)")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({'success': False, 'message': f'Upload failed: {str(e)}'}), 500

@app.route('/delete-pdf', methods=['POST'])
def delete_pdf():
    """Handle PDF file deletion"""
    try:
        data = request.get_json()
        file_path = data.get('path')
        
        if not file_path:
            return jsonify({'success': False, 'message': 'No file path provided'}), 400
        
        # Security check - ensure file is in upload folder
        if not file_path.startswith(UPLOAD_FOLDER + '/'):
            return jsonify({'success': False, 'message': 'Invalid file path'}), 400
        
        if not os.path.exists(file_path):
            return jsonify({'success': False, 'message': 'File not found'}), 404
        
        # Delete the file
        os.remove(file_path)
        
        print(f"🗑️ Deleted: {file_path}")
        return jsonify({'success': True, 'message': 'File deleted successfully'})
        
    except Exception as e:
        print(f"❌ Delete error: {e}")
        return jsonify({'success': False, 'message': f'Delete failed: {str(e)}'}), 500

@app.route('/list-pdfs', methods=['GET'])
def list_pdfs():
    """List all PDF files in the context directory"""
    try:
        pdf_files = []
        
        if os.path.exists(UPLOAD_FOLDER):
            for filename in os.listdir(UPLOAD_FOLDER):
                if filename.lower().endswith('.pdf'):
                    file_path = os.path.join(UPLOAD_FOLDER, filename)
                    stat = os.stat(file_path)
                    
                    pdf_files.append({
                        'name': filename,
                        'path': file_path,
                        'size': stat.st_size,
                        'size_mb': round(get_file_size_mb(file_path), 2),
                        'uploadedAt': stat.st_mtime
                    })
        
        return jsonify(pdf_files)
        
    except Exception as e:
        print(f"❌ List error: {e}")
        return jsonify({'error': f'Failed to list files: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'upload_folder': UPLOAD_FOLDER,
        'max_file_size_mb': MAX_FILE_SIZE // (1024 * 1024),
        'allowed_extensions': list(ALLOWED_EXTENSIONS)
    })

if __name__ == '__main__':
    print("🏥 Clinical Report Assistant - PDF Server")
    print("=" * 50)
    print()
    print("📁 Upload folder:", UPLOAD_FOLDER)
    print("📏 Max file size:", MAX_FILE_SIZE // (1024 * 1024), "MB")
    print("📄 Allowed extensions:", list(ALLOWED_EXTENSIONS))
    print()
    print("🌐 Server starting on http://localhost:8000")
    print("=" * 50)
    print()
    
    app.run(
        host='0.0.0.0',
        port=8000,
        debug=False,   # Disable debug to prevent watchdog restart race
        threaded=True
    )
