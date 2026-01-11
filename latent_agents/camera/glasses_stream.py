"""
Smart Glasses Camera Stream Service

Streams video/audio from Omi Smart Glasses via USB serial.
Provides latest frame for UI display and vision context.
"""

import serial
import struct
import time
import threading
import cv2
import numpy as np
import base64
import os
from typing import Optional, Tuple
from datetime import datetime
from queue import Queue

# Protocol Constants
SYNC_H = 0xA5
SYNC_L = 0x5A
TYPE_IMAGE_START = 0x01
TYPE_IMAGE_CHUNK = 0x02
TYPE_IMAGE_END = 0x03
TYPE_AUDIO = 0x04
TYPE_LOG = 0x05

# Audio/Transcript support
try:
    import pyaudio
    import speech_recognition as sr
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("⚠️ pyaudio/speech_recognition not available - audio disabled")


class GlassesStream:
    """
    Streams video from Omi Smart Glasses.
    
    Features:
    - Background streaming thread
    - Automatic sharpness-based frame selection
    - Base64 encoding for vision API
    - Frame storage for memory
    """
    
    def __init__(
        self,
        serial_port: str = "COM9",
        baud_rate: int = 2000000,
        captures_dir: str = "captures"
    ):
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.captures_dir = captures_dir
        
        # State
        self.running = False
        self.connected = False
        self.serial_conn: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        
        # Frame buffers
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_lock = threading.Lock()
        self.best_frame: Optional[np.ndarray] = None
        self.best_frame_score: float = 0.0
        self.clarity_buffer = []  # (frame, score, timestamp)
        
        # Stats
        self.total_frames = 0
        self.frames_saved = 0
        self.last_save_time = time.time()
        
        # Audio/Transcript
        self.audio_queue = Queue()
        self.transcripts = []  # List of recent transcripts
        self.current_transcript = ""
        self._audio_thread: Optional[threading.Thread] = None
        self._transcript_thread: Optional[threading.Thread] = None
        
        # Ensure captures directory exists
        os.makedirs(captures_dir, exist_ok=True)
    
    def start(self) -> bool:
        """Start the glasses stream."""
        if self.running:
            return True
        
        try:
            self.serial_conn = serial.Serial(
                self.serial_port,
                self.baud_rate,
                timeout=0.1
            )
            self.serial_conn.set_buffer_size(rx_size=65536, tx_size=4096)
            self.serial_conn.dtr = True
            self.serial_conn.rts = True
            
            self.connected = True
            self.running = True
            
            # Start background thread
            self._thread = threading.Thread(target=self._stream_loop, daemon=True)
            self._thread.start()
            
            print(f"✅ Glasses connected on {self.serial_port}")
            return True
            
        except Exception as e:
            print(f"❌ Glasses connection failed: {e}")
            self.connected = False
            return False
    
    def stop(self):
        """Stop the glasses stream."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.serial_conn:
            self.serial_conn.close()
        self.connected = False
        print("🔌 Glasses disconnected")
    
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Get the most recent frame."""
        with self.latest_frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None
    
    def get_best_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """Get the clearest frame from recent buffer."""
        return self.best_frame, self.best_frame_score
    
    def get_frame_base64(self) -> Optional[str]:
        """Get latest frame as base64 for vision API."""
        frame = self.get_latest_frame()
        if frame is None:
            return None
        
        # Resize for API (max 1024px)
        h, w = frame.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            frame = cv2.resize(frame, None, fx=scale, fy=scale)
        
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode('utf-8')
    
    def get_status(self) -> dict:
        """Get stream status."""
        return {
            "connected": self.connected,
            "running": self.running,
            "total_frames": self.total_frames,
            "frames_saved": self.frames_saved,
            "best_clarity": self.best_frame_score,
            "port": self.serial_port,
            "transcripts_count": len(self.transcripts)
        }
    
    def get_transcripts(self, limit: int = 5) -> list:
        """Get recent transcripts."""
        return self.transcripts[-limit:]
    
    def _calculate_sharpness(self, image: np.ndarray) -> float:
        """Calculate image sharpness using Laplacian variance."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return laplacian.var()
    
    def _stream_loop(self):
        """Background thread for streaming."""
        current_image_buffer = bytearray()
        
        while self.running:
            try:
                if not self.serial_conn or not self.serial_conn.is_open:
                    time.sleep(0.1)
                    continue
                
                # Emergency buffer clear
                if self.serial_conn.in_waiting > 50000:
                    self.serial_conn.reset_input_buffer()
                    current_image_buffer = bytearray()
                    continue
                
                # Read packets
                while self.serial_conn.in_waiting:
                    b = self.serial_conn.read(1)
                    if len(b) == 0:
                        break
                    
                    if b[0] == SYNC_H:
                        b2 = self.serial_conn.read(1)
                        if len(b2) > 0 and b2[0] == SYNC_L:
                            # Found sync
                            header = self.serial_conn.read(5)
                            if len(header) == 5:
                                msg_type = header[0]
                                msg_len = struct.unpack("<I", header[1:5])[0]
                                
                                # Read payload
                                payload = b''
                                while len(payload) < msg_len:
                                    chunk = self.serial_conn.read(msg_len - len(payload))
                                    if chunk:
                                        payload += chunk
                                
                                self.serial_conn.read(1)  # Checksum
                                
                                if len(payload) == msg_len:
                                    if msg_type == TYPE_IMAGE_START:
                                        current_image_buffer = bytearray()
                                    
                                    elif msg_type == TYPE_IMAGE_CHUNK:
                                        current_image_buffer.extend(payload)
                                    
                                    elif msg_type == TYPE_IMAGE_END:
                                        self._process_frame(current_image_buffer)
                
                time.sleep(0.001)  # Small yield
                
            except Exception as e:
                print(f"⚠️ Stream error: {e}")
                time.sleep(0.5)
    
    def _process_frame(self, buffer: bytearray):
        """Process a complete frame."""
        if len(buffer) < 1000:
            return
        
        try:
            nparr = np.frombuffer(buffer, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None or img.shape[0] == 0:
                return
            
            self.total_frames += 1
            
            # Rotate for display
            rotated = cv2.rotate(img, cv2.ROTATE_180)
            
            # Update latest frame
            with self.latest_frame_lock:
                self.latest_frame = rotated
            
            # Calculate sharpness
            sharpness = self._calculate_sharpness(rotated)
            current_time = time.time()
            
            # Add to clarity buffer
            self.clarity_buffer.append((rotated, sharpness, current_time))
            
            # Keep only last 1.5 seconds
            self.clarity_buffer = [
                (im, sc, ts) for im, sc, ts in self.clarity_buffer
                if current_time - ts < 1.5
            ]
            
            # Update best frame
            if self.clarity_buffer:
                best = max(self.clarity_buffer, key=lambda x: x[1])
                self.best_frame = best[0]
                self.best_frame_score = best[1]
            
            # Save best frame every second
            if current_time - self.last_save_time >= 1.0 and self.clarity_buffer:
                best_img, best_score, _ = max(self.clarity_buffer, key=lambda x: x[1])
                timestamp = int(current_time * 1000)
                filename = f"{self.captures_dir}/frame_{timestamp}_clarity{int(best_score)}.jpg"
                cv2.imwrite(filename, best_img)
                self.frames_saved += 1
                self.last_save_time = current_time
                
        except Exception as e:
            pass  # Ignore corrupt frames


# Singleton instance
glasses_stream = GlassesStream()
