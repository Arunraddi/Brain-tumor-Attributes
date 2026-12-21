#!/usr/bin/env python3
"""
Simple HTTP server with no-cache headers for development
This ensures the browser always gets fresh files
"""

from http.server import HTTPServer, SimpleHTTPRequestHandler
import sys
import os
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse, parse_qs

class NoCacheHTTPRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Add no-cache headers
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Expires', '0')
        self.send_header('Pragma', 'no-cache')
        SimpleHTTPRequestHandler.end_headers(self)

    def log_message(self, format, *args):
        # Custom logging
        sys.stdout.write("%s - [%s] %s\n" %
                         (self.address_string(),
                          self.log_date_time_string(),
                          format % args))
    
    def do_POST(self):
        """Handle POST requests for PDF upload and management"""
        try:
            if self.path == '/upload-pdf':
                self.handle_pdf_upload()
            elif self.path == '/delete-pdf':
                self.handle_pdf_delete()
            elif self.path == '/list-pdfs':
                self.handle_list_pdfs()
            else:
                self.send_error(404, "Not Found")
        except Exception as e:
            print(f"Error handling POST request: {e}")
            self.send_error(500, "Internal Server Error")
    
    def handle_pdf_upload(self):
        """Handle PDF file upload"""
        try:
            # Parse multipart form data
            content_type = self.headers.get('Content-Type', '')
            if not content_type.startswith('multipart/form-data'):
                self.send_error(400, "Bad Request")
                return
            
            # Read the request body
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                self.send_error(400, "No file uploaded")
                return
            
            # Extract boundary
            boundary = content_type.split('boundary=')[1]
            data = self.rfile.read(content_length)
            
            # Split by boundary
            parts = data.split(f'--{boundary}'.encode())
            file_data = None
            filename = None
            
            for part in parts:
                if b'Content-Disposition: form-data' in part and b'filename=' in part:
                    # Extract filename
                    lines = part.split(b'\r\n')
                    for line in lines:
                        if b'filename=' in line:
                            filename_start = line.find(b'filename="') + 10
                            filename_end = line.find(b'"', filename_start)
                            filename = line[filename_start:filename_end].decode()
                            break
                    
                    # Find the file content (after double CRLF)
                    file_start = part.find(b'\r\n\r\n') + 4
                    if file_start > 4:  # Make sure we found the content
                        file_data = part[file_start:]
                        # Remove trailing boundary markers
                        if file_data.endswith(b'\r\n'):
                            file_data = file_data[:-2]
                    break
            
            if not file_data or not filename:
                self.send_error(400, "No file found in upload")
                return
            
            # Ensure context directory exists
            context_dir = Path("context")
            context_dir.mkdir(exist_ok=True)
            
            # Save the file
            file_path = context_dir / filename
            with open(file_path, 'wb') as f:
                f.write(file_data)
            
            # Send success response
            response = {
                "success": True,
                "message": f"Successfully uploaded {filename}",
                "path": str(file_path),
                "size": len(file_data)
            }
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
            
        except Exception as e:
            print(f"Error uploading PDF: {e}")
            error_response = {
                "success": False,
                "message": f"Upload failed: {str(e)}"
            }
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(error_response).encode())
    
    def handle_pdf_delete(self):
        """Handle PDF file deletion"""
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            data = self.rfile.read(content_length)
            request_data = json.loads(data.decode())
            
            file_path = request_data.get('path')
            if not file_path:
                self.send_error(400, "No file path provided")
                return
            
            # Check if file exists and is in context directory
            path_obj = Path(file_path)
            if not path_obj.exists() or not str(path_obj).startswith('context/'):
                self.send_error(404, "File not found")
                return
            
            # Delete the file
            path_obj.unlink()
            
            response = {"success": True, "message": "File deleted successfully"}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
            
        except Exception as e:
            print(f"Error deleting PDF: {e}")
            error_response = {"success": False, "message": f"Delete failed: {str(e)}"}
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(error_response).encode())
    
    def handle_list_pdfs(self):
        """Handle listing PDF files"""
        try:
            context_dir = Path("context")
            pdf_files = []
            
            if context_dir.exists():
                for file_path in context_dir.glob("*.pdf"):
                    stat = file_path.stat()
                    pdf_files.append({
                        "name": file_path.name,
                        "path": str(file_path),
                        "size": stat.st_size,
                        "uploadedAt": stat.st_mtime
                    })
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(pdf_files).encode())
            
        except Exception as e:
            print(f"Error listing PDFs: {e}")
            self.send_error(500, "Internal Server Error")

def run(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, NoCacheHTTPRequestHandler)
    print(f"=" * 60)
    print(f"🌐 Web Server Starting (No-Cache Mode)")
    print(f"=" * 60)
    print(f"")
    print(f"📡 Server running at: http://localhost:{port}")
    print(f"🔄 Cache disabled - always serving fresh files")
    print(f"")
    print(f"Press Ctrl+C to stop the server")
    print(f"=" * 60)
    print(f"")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped by user")
        sys.exit(0)

if __name__ == '__main__':
    run()
