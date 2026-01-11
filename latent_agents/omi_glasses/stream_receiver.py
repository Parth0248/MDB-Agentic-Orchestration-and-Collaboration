import serial
import struct
import time
import threading
import cv2
import numpy as np
import pyaudio
import queue
import speech_recognition as sr
import io

# Config
SERIAL_PORT = "COM9" # <--- CHECK THIS
BAUD_RATE = 2000000

# Quality Selection Config
CLARITY_BUFFER_SIZE = 10  # Analyze last N frames
CLARITY_UPDATE_INTERVAL = 0.5  # Update best frame every 0.5s
SHARPNESS_THRESHOLD = 100.0  # Minimum acceptable sharpness

# Constants
SYNC_H = 0xA5
SYNC_L = 0x5A
TYPE_IMAGE_START = 0x01
TYPE_IMAGE_CHUNK = 0x02
TYPE_IMAGE_END   = 0x03
TYPE_AUDIO       = 0x04
TYPE_LOG         = 0x05

# State
audio_queue = queue.Queue()
transcript_queue = queue.Queue()
latest_audio_frame = np.zeros(256)
running = True
current_transcript = ""
transcript_history = []

# Image Quality Selection State
clarity_buffer = []  # Buffer of (image, sharpness_score) tuples
best_frame = None
best_frame_score = 0
last_clarity_update = time.time()
total_frames_received = 0
frames_analyzed = 0

def calculate_sharpness(image):
    """Calculate image sharpness using Laplacian variance (higher = sharper)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    return variance

def select_clearest_frame():
    """Select the clearest frame from the buffer"""
    global best_frame, best_frame_score, clarity_buffer
    
    if not clarity_buffer:
        return None
    
    # Find frame with highest sharpness
    clearest = max(clarity_buffer, key=lambda x: x[1])
    best_frame = clearest[0].copy()
    best_frame_score = clearest[1]
    
    # Keep only recent frames
    if len(clarity_buffer) > CLARITY_BUFFER_SIZE:
        clarity_buffer = clarity_buffer[-CLARITY_BUFFER_SIZE:]
    
    return best_frame

def draw_hud(img):
    h, w, c = img.shape
    
    # 1. Darken bottom area for text/visualizer
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h-120), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    
    # 2. Display Quality Metrics (Top Bar)
    cv2.rectangle(img, (0, 0), (w, 60), (0, 0, 0), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Frame stats
    cv2.putText(img, f"FPS: {total_frames_received % 100}", (20, 25), font, 0.6, (0, 255, 0), 2)
    cv2.putText(img, f"Clarity: {best_frame_score:.1f}", (20, 50), font, 0.6, (0, 255, 255), 2)
    cv2.putText(img, f"Buffer: {len(clarity_buffer)}/{CLARITY_BUFFER_SIZE}", (200, 25), font, 0.6, (200, 200, 200), 1)
    cv2.putText(img, f"Analyzed: {frames_analyzed}", (200, 50), font, 0.6, (200, 200, 200), 1)
    
    # Quality indicator
    if best_frame_score > 200:
        quality_color = (0, 255, 0)  # Green = Excellent
        quality_text = "EXCELLENT"
    elif best_frame_score > 100:
        quality_color = (0, 255, 255)  # Yellow = Good
        quality_text = "GOOD"
    else:
        quality_color = (0, 0, 255)  # Red = Poor
        quality_text = "POOR"
    
    cv2.putText(img, quality_text, (w-180, 40), font, 0.8, quality_color, 2)
    
    # 2. Audio Visualizer (Waveform)
    # Draw latest audio frame as a line graph
    if len(latest_audio_frame) > 0:
        # Normalize to height of 50px
        normalized = np.interp(latest_audio_frame, [-32768, 32767], [h-10, h-90]).astype(int)
        points = []
        step = max(1, len(normalized) // w) # Scale to width
        for i in range(0, len(normalized), step):
            x = int((i / len(normalized)) * w * 0.5) + (w//4) # Center it: width/2 centered
            y = normalized[i]
            points.append((x, y))
        
        if len(points) > 1:
            cv2.polylines(img, [np.array(points)], False, (0, 255, 255), 1)

    # 3. Transcripts
    # Show current (pending) or last final
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_y = h - 30
    
    # Show history (last 2 lines)
    for i, line in enumerate(transcript_history[-2:]):
        cv2.putText(img, "> " + line, (20, h - 60 - (i*25)), font, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        
    # Show "Listening" status
    cv2.circle(img, (w-30, 30), 10, (0, 0, 255), -1) # Record Dot
    cv2.putText(img, "REC", (w-70, 35), font, 0.5, (200, 200, 200), 1)

    return img

def transcription_thread():
    recognizer = sr.Recognizer()
    
    # Buffer for transcription (accumulate ~3 seconds)
    accumulated_audio = b''
    last_process_time = time.time()
    
    while running:
        try:
            # We peek at the audio queue? No, we need a separate queue or share data.
            # Ideally, the audio player thread duplicates data to us.
            chunk = transcript_queue.get(timeout=1)
            accumulated_audio += chunk
            
            # Process every 3 seconds or if buffer gets big
            if time.time() - last_process_time > 3.0 or len(accumulated_audio) > 16000*2*5: # 5 seconds
                if len(accumulated_audio) > 16000*2*0.5: # At least 0.5 sec
                    # Create AudioData
                    audio_data = sr.AudioData(accumulated_audio, 16000, 2)
                    try:
                        # Use Google for now
                        text = recognizer.recognize_google(audio_data)
                        transcript_history.append(text)
                        if len(transcript_history) > 5: transcript_history.pop(0)
                        print(f"Transcript: {text}")
                    except sr.UnknownValueError:
                        pass # No speech
                    except Exception as e:
                        print(f"SR Error: {e}")
                    
                    accumulated_audio = b'' # Clear buffer? Or keep trailing?
                    # For simple chunks, clearing is fine but might cut words. 
                    # A proper stream requires a smarter buffer, but this is a hack.
                    last_process_time = time.time()
                    
        except queue.Empty:
            continue

def audio_player_thread():
    global latest_audio_frame
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, output=True)
    
    while running:
        try:
            data = audio_queue.get(timeout=1)
            stream.write(data)
            
            # For Visualizer
            latest_audio_frame = np.frombuffer(data, dtype=np.int16)
            
            # For Transcription
            transcript_queue.put(data)
            
        except queue.Empty:
            continue
            
    stream.stop_stream()
    stream.close()
    p.terminate()

import serial.tools.list_ports

def main():
    global running, total_frames_received, frames_analyzed, best_frame, best_frame_score
    global clarity_buffer, last_clarity_update, display_img
    
    # 1. List Ports for User Convenience
    ports = serial.tools.list_ports.comports()
    print("\n--- Available Ports ---")
    for p in ports:
        print(f"  {p.device} - {p.description}")
    print("-----------------------\n")

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        
        # Increase serial buffer sizes to prevent overflow
        ser.set_buffer_size(rx_size=65536, tx_size=4096)
        
        # IMPORTANT: Assert DTR/RTS for Native USB to wake up!
        ser.dtr = True 
        ser.rts = True
        print(f"Connected to {SERIAL_PORT}. DTR/RTS Set.")
        print(f"Serial buffers: RX=64KB TX=4KB")
        
    except Exception as e:
        print(f"FATAL: Failed to open {SERIAL_PORT}: {e}")
        print(">> Please edit lines 12-13 to match one of the ports listed above.")
        return

    print("--- Omi Glasses V2 (Waiting for Data...) ---")
    
    threading.Thread(target=audio_player_thread, daemon=True).start()
    threading.Thread(target=transcription_thread, daemon=True).start()
    
    current_image_buffer = bytearray()
    
    # Smart Selection State
    capture_buffer = []
    last_selection_time = time.time()
    last_data_time = time.time()
    data_received = False
    frames_skipped = 0
    
    # Default black image
    display_img = np.zeros((1536, 2048, 3), dtype=np.uint8) # Default QXGA size
    
    cv2.namedWindow("Omi Glasses HUD", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Omi Glasses HUD", 800, 600)
    
    while running:
        # Update UI even if no new image
        # Create a larger canvas for the HUD to make text readable
        hud_h, hud_w = 600, 800
        hud_canvas = cv2.resize(display_img, (hud_w, hud_h), interpolation=cv2.INTER_LINEAR)
        
        hud = draw_hud(hud_canvas)
        cv2.imshow("Omi Glasses HUD", hud)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            break

        # Check for Silence
        if not data_received and (time.time() - last_data_time > 3.0):
            print(f"WARNING: No data received on {SERIAL_PORT} for {int(time.time() - last_data_time)} seconds.")
            print("  -> Is the Firmware Flashed?")
            print("  -> Is the correct Port selected?")
            print("  -> Try unplugging/replugging the glasses.")
            last_data_time = time.time() # Reset warning timer

        # Serial Reading (Non-blocking-ish)
        # We read as much as possible to clear buffer
        if ser.in_waiting > 0:
            data_received = True
            
            # Emergency buffer clear if overwhelmed (>50KB pending)
            if ser.in_waiting > 50000:
                print(f"⚠️ Buffer overflow! Clearing {ser.in_waiting} bytes...")
                ser.reset_input_buffer()
                current_image_buffer = bytearray()
                frames_skipped += 1
                continue
            
            # Simple state machine
            # (Same logic as before but optimized)
            while ser.in_waiting:
                # Need optimized read
                b = ser.read(1)
                if len(b) == 0: break
                if b[0] == SYNC_H:
                    b2 = ser.read(1)
                    if len(b2) > 0 and b2[0] == SYNC_L:
                        # Found Sync
                        header = ser.read(5) 
                        if len(header) == 5:
                            msg_type = header[0]
                            msg_len = struct.unpack("<I", header[1:5])[0]
                            # ROBUST READ LOOP
                            payload = b''
                            while len(payload) < msg_len:
                                remaining = msg_len - len(payload)
                                chunk = ser.read(remaining)
                                if not chunk:
                                    time.sleep(0.001)
                                    continue
                                payload += chunk
                            
                            ser.read(1) # Checksum
                            
                            if len(payload) == msg_len:
                                if msg_type == TYPE_AUDIO:
                                    audio_queue.put(payload)
                                    
                                elif msg_type == TYPE_IMAGE_START:
                                    current_image_buffer = bytearray()
                                    
                                elif msg_type == TYPE_IMAGE_CHUNK:
                                    current_image_buffer.extend(payload)
                                    
                                elif msg_type == TYPE_IMAGE_END:
                                    if len(current_image_buffer) > 1000:  # Minimum valid JPEG size
                                        try:
                                            nparr = np.frombuffer(current_image_buffer, np.uint8)
                                            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                                            if img is not None and img.shape[0] > 0 and img.shape[1] > 0:
                                                total_frames_received += 1
                                                
                                                # Rotate for display
                                                rotated_img = cv2.rotate(img, cv2.ROTATE_180)
                                                
                                                # Calculate sharpness for smart selection
                                                sharpness = calculate_sharpness(rotated_img)
                                                frames_analyzed += 1
                                                
                                                # Add to clarity buffer
                                                clarity_buffer.append((rotated_img, sharpness))
                                                
                                                # Update best frame periodically
                                                if time.time() - last_clarity_update > CLARITY_UPDATE_INTERVAL:
                                                    display_img = select_clearest_frame()
                                                    if display_img is not None:
                                                        last_clarity_update = time.time()
                                                        print(f"📸 Best frame: Sharpness={best_frame_score:.1f}")
                                                else:
                                                    # Show latest for real-time feel
                                                    display_img = rotated_img
                                                
                                                # 2. Check Timer (1 Second Window)
                                                if time.time() - last_selection_time >= 1.0:
                                                    if len(capture_buffer) > 0:
                                                        # 3. Pick the Winner (Max Sharpness)
                                                        best_frame, best_score = max(capture_buffer, key=lambda x: x[1])
                                                        
                                                        # 4. Save Winner
                                                        timestamp = int(time.time() * 1000)
                                                        filename = f"captures/best_{timestamp}_score{int(best_score)}.jpg"
                                                        cv2.imwrite(filename, best_frame)
                                                        print(f"Saved Best Frame: {filename} (Score: {int(best_score)} vs Avg: {int(np.mean([x[1] for x in capture_buffer]))})")
                                                        
                                                        # 5. Clear Buffer
                                                        capture_buffer = []
                                                    
                                                    last_selection_time = time.time()
                                        except cv2.error as e:
                                            print(f"CV2 Error (corrupt frame, skipping): {str(e)[:50]}")
                                        except Exception as e:
                                            print(f"Frame Error: {e}")

    ser.close()

if __name__ == "__main__":
    main()
