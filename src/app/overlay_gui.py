import tkinter as tk
from tkinter import messagebox
import threading
try:
    import pyautogui
except (ImportError, KeyError):
    # Handle headless environments where DISPLAY is not set
    pyautogui = None

class FloatingOverlay:
    def __init__(self, on_capture_callback):
        self.root = tk.Tk()
        self.root.title("Depression Detector")
        self.root.geometry("300x150+100+100")
        self.root.attributes("-topmost", True)
        self.root.configure(bg='white')
        
        self.on_capture_callback = on_capture_callback
        
        # Label to show status
        self.status_label = tk.Label(self.root, text="Ready", font=("Arial", 12), bg='white')
        self.status_label.pack(pady=10)
        
        # Result Label
        self.result_label = tk.Label(self.root, text="No data", font=("Arial", 10, "bold"), bg="#f0f0f0", width=30, height=2)
        self.result_label.pack(pady=5)

        # Capture Button
        self.capture_btn = tk.Button(self.root, text="Capture & Analyze", command=self.trigger_capture, bg="#007bff", fg="white", font=("Arial", 10, "bold"))
        self.capture_btn.pack(pady=10)
        
        # Bind virtual event for thread-safe UI updates
        self.root.bind("<<UpdateResult>>", self._handle_update_event)
        self.pending_result = None
        
        # Make window semi-transparent (optional, maybe distracting)
        # self.root.attributes("-alpha", 0.9)

    def trigger_capture(self):
        self.status_label.config(text="Capturing...", fg="blue")
        self.root.update()
        
        # Run in thread to avoid freezing UI
        threading.Thread(target=self._process_capture).start()
        
    def _process_capture(self):
        # Callback to main controller
        result = self.on_capture_callback()
        
        # Safely pass result to main thread
        self.pending_result = result
        try:
            self.root.event_generate("<<UpdateResult>>")
        except tk.TclError:
            pass # GUI closed

    def _handle_update_event(self, event):
        if self.pending_result:
            self._update_result(self.pending_result)

    def _update_result(self, result):
        label, confidence = result
        self.status_label.config(text="Done", fg="green")
        
        if label == 1:
            self.result_label.config(text=f"DETECTED (Conf: {confidence:.2f})", bg="#ffcccc", fg="#cc0000") # Red
        else:
            self.result_label.config(text=f"Clean (Conf: {confidence:.2f})", bg="#ccffcc", fg="#006600") # Green

    def start(self):
        self.root.mainloop()

if __name__ == "__main__":
    def mock_capture():
        import time
        time.sleep(1)
        return (1, 0.85)
        
    app = FloatingOverlay(mock_capture)
    app.start()
