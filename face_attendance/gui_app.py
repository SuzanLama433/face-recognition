import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import face_recognition
import os
import pickle
import csv
from datetime import datetime
from PIL import Image, ImageTk

ENCODING_FILE = "encodings.pickle"
KNOWN_FOLDER = "known_faces"
ATTENDANCE_FILE = "attendance.csv"

# Create folder if missing
os.makedirs(KNOWN_FOLDER, exist_ok=True)

# Load known encodings
if os.path.exists(ENCODING_FILE):
    try:
        with open(ENCODING_FILE, "rb") as f:
            known_encodings, known_names = pickle.load(f)
    except Exception as e:
        print("Error loading pickle:", e)
        known_encodings, known_names = [], []
else:
    known_encodings, known_names = [], []

# Create attendance file if missing
if not os.path.exists(ATTENDANCE_FILE):
    open(ATTENDANCE_FILE, "w").close()
class CameraWindow:
    def __init__(self, mode):
        self.mode = mode
        self.window = tk.Toplevel()
        self.window.title("Camera")
        self.window.configure(bg="#f0f0f0")
        self.window.geometry("720x560")

        self.lmain = tk.Label(self.window, bg="#f0f0f0")
        self.lmain.pack(padx=10, pady=10)

        # Stop button
        stop_btn = tk.Button(self.window, text="Stop Attendance",
                             font=("Helvetica", 14),
                             bg="#ff6666", fg="white",
                             command=self.on_close)
        stop_btn.pack(pady=10)

        self.cap = cv2.VideoCapture(0)
        self.marked_names = set()
        self.running = True
        self.frame_count = 0

        if self.mode == "register":
            self.window.after(10, self.register_loop)
        else:
            self.window.after(10, self.capture_attendance)

        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.running = False
        if self.cap.isOpened():
            self.cap.release()
        self.window.destroy()

    # --- registration loop ---
    def register_loop(self):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.lmain.imgtk = imgtk
        self.lmain.configure(image=imgtk)
        self.window.after(10, self.register_loop)

    def capture_for_register(self, name):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Camera error.")
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb)
        if len(boxes) == 0:
            messagebox.showerror("Error", "No face detected.")
            return

        encoding = face_recognition.face_encodings(rgb, boxes)[0]
        image_path = f"{KNOWN_FOLDER}/{name}.jpg"
        cv2.imwrite(image_path, frame)

        known_encodings.append(encoding)
        known_names.append(name)
        with open(ENCODING_FILE, "wb") as f:
            pickle.dump((known_encodings, known_names), f)

        messagebox.showinfo("Success", f"{name} registered successfully!")
        self.on_close()

    # --- optimized attendance loop every 5 sec ---
    def capture_attendance(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Camera error")
            self.on_close()
            return

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        self.frame_count = (self.frame_count + 1) % 3
        if self.frame_count == 0:
            boxes = face_recognition.face_locations(rgb_small)
            encodings = face_recognition.face_encodings(rgb_small, boxes)

            for encoding, box in zip(encodings, boxes):
                matches = face_recognition.compare_faces(known_encodings, encoding)
                name = "Unknown"

                if True in matches:
                    idx = matches.index(True)
                    name = known_names[idx]
                    if name not in self.marked_names:
                        self.mark_attendance(name)
                        self.marked_names.add(name)
                        messagebox.showinfo("Attendance", f"{name}, you are present")
                else:
                    messagebox.showwarning("Attendance", "You are not registered")

                # Scale box back to original frame size
                top, right, bottom, left = [v * 4 for v in box]
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, name, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Show frame in Tkinter
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.lmain.imgtk = imgtk
        self.lmain.configure(image=imgtk)

        # repeat after 5 seconds if still running
        if self.running:
            self.window.after(5000, self.capture_attendance)

    def mark_attendance(self, name):
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        print(f"Attendance marked for {name}")


class App:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("Face Attendance Dashboard")
        self.window.configure(bg="#f0f0f0")
        self.window.geometry("500x400")

        tk.Label(self.window, text="Face Attendance Dashboard",
                 font=("Helvetica", 22, "bold"),
                 fg="#000000", bg="#f0f0f0").pack(pady=20)

        tk.Button(self.window, text="Register Face", font=("Helvetica", 16),
                  bg="#90ee90", fg="#000000", width=20, height=2,
                  command=self.open_register).pack(pady=10)

        tk.Button(self.window, text="Take Attendance", font=("Helvetica", 16),
                  bg="#87cefa", fg="#000000", width=20, height=2,
                  command=self.open_attendance).pack(pady=10)

        tk.Button(self.window, text="View Attendance", font=("Helvetica", 16),
                  bg="#ffcc80", fg="#000000", width=20, height=2,
                  command=self.view_attendance).pack(pady=10)

        self.window.mainloop()

    # Open register name window
    def open_register(self):
        name_window = tk.Toplevel()
        name_window.title("Enter Name")
        name_window.configure(bg="#f0f0f0")
        name_window.geometry("300x150")

        tk.Label(name_window, text="Enter Person Name:", fg="#000000",
                 bg="#f0f0f0").pack(pady=10)
        name_entry = tk.Entry(name_window, font=("Helvetica", 14))
        name_entry.pack()

        def start_register():
            name = name_entry.get().strip()
            if name == "":
                messagebox.showerror("Error", "Name cannot be empty!")
                return
            cam = CameraWindow("register")
            cam.window.after(
                2000,
                lambda: cam.capture_for_register(name)
            )
            name_window.destroy()

        tk.Button(name_window, text="Start", font=("Helvetica", 14),
                  bg="#90ee90", fg="#000000", command=start_register).pack(pady=10)

    # Open attendance window
    def open_attendance(self):
        CameraWindow("attendance")

    # View attendance records
    def view_attendance(self):
        att_window = tk.Toplevel()
        att_window.title("Attendance Records")
        att_window.configure(bg="#f0f0f0")
        att_window.geometry("500x400")

        cols = ("Name", "Time")
        tree = ttk.Treeview(att_window, columns=cols, show="headings")
        tree.heading("Name", text="Name")
        tree.heading("Time", text="Time")
        tree.pack(expand=True, fill="both", padx=10, pady=10)

        scrollbar = ttk.Scrollbar(att_window, orient="vertical", command=tree.yview)
        tree.configure(yscroll=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        if os.path.exists(ATTENDANCE_FILE):
            with open(ATTENDANCE_FILE, "r") as f:
                reader = csv.reader(f)
                for row in reader:
                    tree.insert("", "end", values=row)


App()