"""Local desktop controls. Camera opens only after an operator action."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .config import Config
from .core import Engine, LatestFrameCapture, open_capture
from .alerts import sound_alert


class OperatorUI:
    def __init__(self, root: tk.Tk, config: Config, config_path: Path):
        self.root, self.config, self.config_path = root, config, config_path
        # Control messages are retained; high-rate frame updates share one slot.
        self.messages = queue.Queue()
        self.message_lock = threading.Lock()
        self.latest_update = None
        self.message_sequence = 0
        self.stop_event, self.pause_event = threading.Event(), threading.Event()
        self.worker = None
        self.operation = None
        self.reference_invalidated = False
        self.frame = None
        self.display_box = None
        self.drag_start = None
        self.image_ref = None
        self.canvas_image = None
        self.canvas_roi = None
        self.event_count = 0
        self.fault_count = 0
        self.fault_latched = False
        self.latched = False
        self.closing = False
        root.title("Doloop • PET — საცდელი ინსპექცია")
        root.geometry("1220x860")
        root.minsize(960, 720)
        root.protocol("WM_DELETE_WINDOW", self.close)
        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="DOLOOP / გამჭვირვალე PET", font=("Segoe UI", 17, "bold")).pack(anchor="w")
        ttk.Label(outer, text="საცდელი აღმოჩენა • ლოკალური შენახვა • შედეგი საჭიროებს ოპერატორის შეფასებას").pack(anchor="w", pady=(0, 8))
        src = ttk.Frame(outer)
        src.pack(fill="x")
        self.source_kind = tk.StringVar(value="camera" if isinstance(config.source, int) else "file")
        self.source = tk.StringVar(value=str(config.source))
        self.controls = []
        for text, value in [("ვიდეო", "file"), ("კამერა №", "camera")]:
            widget = ttk.Radiobutton(src, text=text, variable=self.source_kind, value=value)
            widget.pack(side="left")
            self.controls.append(widget)
        entry = ttk.Entry(src, textvariable=self.source)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        self.controls.append(entry)
        button = ttk.Button(src, text="ფაილის არჩევა", command=self.choose_file)
        button.pack(side="left")
        self.controls.append(button)

        settings = ttk.LabelFrame(outer, text="პარამეტრები — ROI, რეჟიმი და მგრძნობელობა", padding=8)
        settings.pack(fill="x", pady=8)
        self.vars = {}
        fields = [("threshold", "სხვაობის ზღვარი", config.threshold),
                  ("min_area_px", "მინ. ფართობი (px²)", config.min_area_px),
                  ("pre_seconds", "მოვლენამდე (წმ)", config.pre_seconds),
                  ("post_seconds", "შემდეგ (წმ)", config.post_seconds),
                  ("mm_per_px_x", "ჰორიზ. mm/px", config.mm_per_px_x or ""),
                  ("mm_per_px_y", "ვერტიკ. mm/px", config.mm_per_px_y or "")]
        for i, (key, label, value) in enumerate(fields):
            row, col = divmod(i, 3)
            ttk.Label(settings, text=label).grid(row=row, column=col*2, sticky="w", padx=(0, 4), pady=3)
            var = tk.StringVar(value=str(value))
            self.vars[key] = var
            entry = ttk.Entry(settings, textvariable=var, width=10)
            entry.grid(row=row, column=col*2+1, sticky="w", padx=(0, 18))
            self.controls.append(entry)
        ttk.Label(settings, text="რეჟიმი").grid(row=2, column=0, sticky="w")
        self.mode = tk.StringVar(value="კალიბრაციის გარეშე" if config.detection_mode == "spatial" else config.detection_mode)
        combo = ttk.Combobox(settings, textvariable=self.mode, values=["კალიბრაციის გარეშე", "combined", "reference", "local"], state="readonly", width=23)
        combo.grid(row=2, column=1, sticky="w")
        self.mode_widget = combo
        self.controls.append(combo)
        self.sound = tk.BooleanVar(value=config.audible_alert)
        sound = ttk.Checkbutton(settings, text="ხმოვანი სიგნალი", variable=self.sound)
        sound.grid(row=2, column=2, columnspan=2, sticky="w")
        self.controls.append(sound)
        self.clean = tk.BooleanVar(value=False)
        clean = ttk.Checkbutton(settings, text="საკალიბრაციო კადრები სუფთა ნიმუშია", variable=self.clean)
        clean.grid(row=2, column=4, columnspan=2, sticky="w")
        self.clean_control = clean
        self.controls.append(clean)
        ttk.Label(settings, text="კამერის ზომა").grid(row=3, column=0, sticky="w", pady=4)
        initial_size = f"{config.camera_width}x{config.camera_height}"
        self.camera_size = tk.StringVar(value=initial_size)
        sizes = list(dict.fromkeys(["1280x720", "640x480", "1920x1080", initial_size]))
        self.camera_size_widget = ttk.Combobox(settings, textvariable=self.camera_size, values=sizes, state="readonly", width=15)
        self.camera_size_widget.grid(row=3, column=1, sticky="w")
        self.controls.append(self.camera_size_widget)
        self.mode_help = tk.StringVar()
        ttk.Label(settings, textvariable=self.mode_help, wraplength=680).grid(row=3, column=2, columnspan=4, sticky="w", padx=8)

        self.canvas = tk.Canvas(outer, bg="#14202b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(450, 100, text="აირჩიეთ ვიდეო და დააჭირეთ „კადრის ნახვა“\nშემდეგ მაუსით შემოსაზღვრეთ ფირის ROI", fill="white", font=("Segoe UI", 14))
        self.canvas.bind("<ButtonPress-1>", self.drag_begin)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.roi_text = tk.StringVar(value=f"ROI x,y,w,h: {config.roi}")
        ttk.Label(outer, textvariable=self.roi_text).pack(anchor="w")
        self.banner = tk.Label(outer, text="მზადაა — კამერა არ არის გახსნილი", bg="#dce8f0", anchor="w", padx=10, pady=8, font=("Segoe UI", 12, "bold"))
        self.banner.pack(fill="x", pady=5)
        self.stats = tk.StringVar(value="კალიბრაციის გარეშე რეჟიმში ROI მონიშნეთ და დაიწყეთ; PET-ზე სიზუსტე ჯერ არ არის დადასტურებული.")
        ttk.Label(outer, textvariable=self.stats, wraplength=1150).pack(anchor="w")
        self.notice = tk.StringVar()
        ttk.Label(outer, textvariable=self.notice, foreground="#8a4a00", wraplength=1150).pack(anchor="w")
        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(8, 0))
        for label, action in [("1. კადრის ნახვა", self.preview), ("2. კალიბრაცია", self.calibrate), ("3. დაწყება", self.start), ("შენახვა", self.save)]:
            b = ttk.Button(buttons, text=label, command=action)
            b.pack(side="left", padx=(0, 6))
            self.controls.append(b)
            if action == self.calibrate:
                self.calibration_button = b
        self.pause_button = ttk.Button(buttons, text="პაუზა", command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=6)
        self.stop_button = ttk.Button(buttons, text="გაჩერება", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        ttk.Button(buttons, text="განგაშის მოხსნა", command=self.ack).pack(side="left", padx=6)
        ttk.Button(buttons, text="ჩანაწერები", command=self.open_records).pack(side="right")
        self.source.trace_add("write", self.source_changed)
        self.source_kind.trace_add("write", self.source_changed)
        self.mode.trace_add("write", self.mode_changed)
        self.camera_size.trace_add("write", self.source_changed)
        self.mode_changed()
        root.after(50, self.poll)

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def source_changed(self, *_):
        self.clean.set(False)
        self.reference_invalidated = True
        self.clear_physical_scale()

    def clear_physical_scale(self):
        for name in ("mm_per_px_x", "mm_per_px_y"):
            self.vars[name].set("")
            setattr(self.config, name, None)
        self.stats.set("წყარო/ზომა შეიცვალა — ფიზიკური მასშტაბი უცნობია; ზომები დროებით პიქსელებშია.")

    def selected_mode(self):
        return "spatial" if self.mode.get() == "კალიბრაციის გარეშე" else self.mode.get()

    def mode_changed(self, *_):
        spatial = self.selected_mode() == "spatial"
        self.mode_help.set("სუფთა ფონის კალიბრაცია არ სჭირდება; ჩრდილმა და ბზინვარებამ შეიძლება განგაში გამოიწვიოს."
                           if spatial else "ეს რეჟიმი სუფთა ფონის კალიბრაციას საჭიროებს. წყაროს, ზომის ან ROI-ის შეცვლის შემდეგ გააკალიბრეთ.")
        if self.operation is None or not self.busy():
            self.clean_control.configure(state="disabled" if spatial else "normal")
            self.calibration_button.configure(state="disabled" if spatial else "normal")

    def can_edit_roi(self):
        return not self.busy() or self.operation == "preview"

    def choose_file(self):
        path = filedialog.askopenfilename(title="აირჩიეთ ადგილობრივი ვიდეო", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if path:
            self.source_kind.set("file")
            self.source.set(path)
            self.clean.set(False)

    def collect(self):
        data = self.config.to_dict()
        src = self.source.get().strip()
        if self.source_kind.get() == "camera":
            data["source"] = int(src)
            if data["source"] < 0:
                raise ValueError("კამერის ნომერი უნდა იყოს 0 ან მეტი")
            if data["source"] != self.config.source:
                # Keep file/demo references separate from a newly selected camera.
                data["reference_file"] = str(Path("calibration") / f"camera_{data['source']}_reference.npz")
            width, height = map(int, self.camera_size.get().split("x"))
            if (width, height) != (self.config.camera_width, self.config.camera_height):
                self.reference_invalidated = True
                self.clean.set(False)
                self.clear_physical_scale()
            data["camera_width"], data["camera_height"] = width, height
            data["camera_fps"] = 30.0
        else:
            if not Path(src).is_file():
                raise ValueError("ვიდეოფაილი ვერ მოიძებნა")
            data["source"] = str(Path(src).resolve())
        for key, var in self.vars.items():
            value = var.get().strip()
            data[key] = None if key.startswith("mm_") and not value else (int(value) if key == "min_area_px" else float(value))
        data["detection_mode"] = self.selected_mode()
        data["audible_alert"] = self.sound.get()
        self.config = Config.from_dict(data)
        self.config.validate()
        return self.config

    def save(self):
        try:
            self.collect().save(self.config_path)
            self.stats.set(f"პარამეტრები შენახულია: {self.config_path}")
        except Exception as exc:
            messagebox.showerror("პარამეტრები", str(exc))

    def enqueue(self, data):
        data = dict(data)
        with self.message_lock:
            self.message_sequence += 1
            data["_sequence"] = self.message_sequence
            if data.get("preview_bgr") is not None and data.get("status") in {"running", "preview"}:
                data["_queued_at"] = time.perf_counter()
                self.latest_update = data
            else:
                # Calibration, errors, terminal state and worker_done never compete
                # with preview frames for a small queue and cannot be discarded.
                self.messages.put_nowait(data)

    def launch(self, operation):
        if self.busy():
            return
        try:
            cfg = self.collect()
            if operation == "run" and self.reference_invalidated and cfg.detection_mode != "spatial":
                raise ValueError("წყარო ან ROI შეიცვალა — ინსპექციამდე სუფთა ნიმუშზე ხელახლა გააკალიბრეთ. კამერის ნახვას კალიბრაცია არ სჭირდება.")
            cfg.save(self.config_path)
        except Exception as exc:
            messagebox.showerror("პარამეტრები", str(exc))
            return
        self.stop_event.clear()
        self.pause_event.clear()
        with self.message_lock:
            self.latest_update = None
            while not self.messages.empty():
                self.messages.get_nowait()
        self.operation = operation
        self.pause_button.configure(text="პაუზა", state="normal" if operation == "run" else "disabled")
        self.stop_button.configure(state="normal")
        self.event_count = 0
        self.fault_count = 0
        self.fault_latched = False
        self.latched = False
        for control in self.controls:
            control.configure(state="disabled")
        self.banner.configure(text="მიმდინარეობს…", bg="#dce8f0")

        def work():
            try:
                if operation == "preview":
                    cap = open_capture(cfg)
                    reader = None
                    try:
                        live = isinstance(cfg.source, int)
                        if live:
                            reader = LatestFrameCapture(cap).start()
                        last_received = time.perf_counter()
                        while not self.stop_event.is_set():
                            if reader is not None:
                                packet = reader.take(timeout=.25)
                                if packet is None:
                                    if time.perf_counter() - last_received > 5:
                                        raise RuntimeError("კამერიდან 5 წამია კადრი არ მოსულა; შეამოწმეთ შეერთება.")
                                    continue
                                frame = packet.frame
                                last_received = packet.received_at
                                capture_stats = reader.stats()
                            else:
                                ok, frame = cap.read()
                                if not ok:
                                    raise RuntimeError("კადრი ვერ წაიკითხა; შეამოწმეთ წყარო/კოდეკი")
                                capture_stats = {"capture_fps": 0}
                            message = ("კამერის პირდაპირი ხედი — ინსპექცია და ჩაწერა გამორთულია. შეგიძლიათ ROI-ის მონიშვნა; დასასრულებლად დააჭირეთ „გაჩერება“."
                                       if live else "კადრის ნახვა — ინსპექცია და ჩაწერა გამორთულია. მაუსით შემოსაზღვრეთ ROI.")
                            self.enqueue({"preview_bgr": frame, "status": "preview", "message": message,
                                          "capture_fps": capture_stats["capture_fps"],
                                          "frame_age_ms": max(0, time.perf_counter() - last_received) * 1000 if live else 0,
                                          "source": {"is_camera": live, "width": frame.shape[1], "height": frame.shape[0]}})
                            if not live:
                                break
                        if live:
                            self.enqueue({"status": "preview_stopped", "message": "კამერის ხედი გაჩერებულია. ინსპექცია არ ჩატარებულა და ვიდეო არ ჩაწერილა."})
                    finally:
                        if reader is not None:
                            if not reader.close(timeout=2):
                                raise RuntimeError("კამერის დრაივერი არ პასუხობს; გასათავისუფლებლად დახურეთ პროგრამა.")
                        else:
                            cap.release()
                else:
                    engine = Engine(cfg, on_update=self.enqueue)
                    if operation == "calibrate":
                        result = engine.calibrate(stop_event=self.stop_event)
                        self.enqueue({"status": "calibrated", "message": "სუფთა ფონის კალიბრაცია შენახულია. შესაძლებელია ინსპექციის დაწყება."})
                    else:
                        if isinstance(cfg.source, int) and cfg.detection_mode != "spatial":
                            metadata = engine.load_reference()
                            if metadata.get("source") != str(cfg.source):
                                raise ValueError("ეს კალიბრაცია სხვა წყაროს ეკუთვნის. კამერისთვის სუფთა ნიმუშზე ახალი კალიბრაციაა საჭირო.")
                        result = engine.run(stop_event=self.stop_event, pause_event=self.pause_event)
                        self.enqueue({"status": "finished", "message": "ინსპექცია დასრულდა. შედეგები შეამოწმეთ ჩანაწერებში.", "summary": result})
            except Exception as exc:
                self.enqueue({"status": "error", "message": str(exc)})
            finally:
                self.enqueue({"worker_done": True})
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def preview(self):
        self.launch("preview")

    def calibrate(self):
        if self.selected_mode() == "spatial":
            messagebox.showinfo("კალიბრაცია არ სჭირდება", "ამ რეჟიმში მონიშნეთ ფირის ROI და დააჭირეთ „დაწყება“.")
            return
        if not self.clean.get():
            messagebox.showinfo("სუფთა ნიმუში", "კალიბრაციამდე მონიშნეთ, რომ პირველი საკალიბრაციო კადრები სუფთა ფირს აჩვენებს. ვიდეოსთვის გამოიყენება დასაწყისი; კამერისთვის — ახლანდელი ნიმუში.")
            return
        self.launch("calibrate")

    def start(self):
        self.launch("run")

    def pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_button.configure(text="პაუზა")
        else:
            self.pause_event.set()
            self.pause_button.configure(text="გაგრძელება")
            self.banner.configure(text="პაუზა — ინსპექცია არ მიმდინარეობს", bg="#ffdda5")

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()
        self.stats.set("კამერის ხედის გაჩერება…" if self.operation == "preview" else "გაჩერება მოთხოვნილია; მიმდინარეობს ვიდეოჩანაწერის დახურვა…")

    def ack(self):
        self.latched = False
        self.fault_latched = False
        self.banner.configure(text="განგაში მოხსნილია — შეაფასეთ შენახული საეჭვო უბანი", bg="#dce8f0")

    def open_records(self):
        path = Path(self.config.output_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(path)
        else:
            messagebox.showinfo("ჩანაწერები", str(path))

    def draw(self):
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        scale = min(cw / w, ch / h)
        dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
        ox, oy = (cw-dw)//2, (ch-dh)//2
        resized = cv2.resize(self.frame, (dw, dh), interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        self.image_ref = ImageTk.PhotoImage(image)
        if self.canvas_image is None:
            self.canvas.delete("all")
            self.canvas_image = self.canvas.create_image(ox, oy, image=self.image_ref, anchor="nw")
            self.canvas_roi = self.canvas.create_rectangle(0, 0, 0, 0, outline="#41dfc2", width=2, tags="roi")
        else:
            self.canvas.coords(self.canvas_image, ox, oy)
            self.canvas.itemconfigure(self.canvas_image, image=self.image_ref)
        self.display_box = (ox, oy, dw, dh)
        self.draw_roi()

    def draw_roi(self):
        if self.display_box is None or self.canvas_roi is None:
            return
        ox, oy, dw, dh = self.display_box
        x, y, rw, rh = self.config.roi
        self.canvas.coords(self.canvas_roi, ox+x*dw, oy+y*dh, ox+(x+rw)*dw, oy+(y+rh)*dh)

    def point(self, event):
        if self.display_box is None:
            return None
        ox, oy, w, h = self.display_box
        return (min(1., max(0., (event.x-ox)/w)), min(1., max(0., (event.y-oy)/h)))

    def drag_begin(self, event):
        if self.can_edit_roi():
            self.drag_start = self.point(event)

    def drag_move(self, event):
        if self.drag_start is None or not self.can_edit_roi():
            return
        end = self.point(event)
        x, y = min(end[0], self.drag_start[0]), min(end[1], self.drag_start[1])
        w, h = abs(end[0]-self.drag_start[0]), abs(end[1]-self.drag_start[1])
        if w >= .02 and h >= .02:
            self.config.roi = (x, y, w, h)
            self.reference_invalidated = True
            self.clean.set(False)
            suffix = " — მზადაა დაწყებისთვის" if self.selected_mode() == "spatial" else " — საჭიროა ახალი კალიბრაცია"
            self.roi_text.set("ROI x,y,w,h: " + ", ".join(f"{v:.3f}" for v in self.config.roi) + suffix)
            self.draw_roi()

    def drag_end(self, event):
        self.drag_move(event)
        self.drag_start = None

    def poll(self):
        # Snapshot once. A producer cannot prolong this callback by adding frames
        # while Tk is drawing, so Stop/input handling gets a turn every ~50 ms.
        with self.message_lock:
            pending = [self.latest_update] if self.latest_update is not None else []
            self.latest_update = None
            for _ in range(min(self.messages.qsize(), 16)):
                pending.append(self.messages.get_nowait())
        pending.sort(key=lambda item: item.get("_sequence", 0))
        newest_frame = None
        for data in pending:
                if data.get("worker_done"):
                    self.operation = None
                    for control in self.controls:
                        control.configure(state="normal")
                    self.mode_widget.configure(state="readonly")
                    self.camera_size_widget.configure(state="readonly")
                    self.pause_button.configure(state="disabled")
                    self.stop_button.configure(state="disabled")
                    self.mode_changed()
                    continue
                if data.get("preview_bgr") is not None:
                    newest_frame = data["preview_bgr"]
                count = data.get("event_count", self.event_count)
                faults = data.get("fault_count", self.fault_count)
                if (count > self.event_count or faults > self.fault_count) and self.config.audible_alert:
                    sound_alert()
                if count > self.event_count:
                    self.latched = True
                if faults > self.fault_count:
                    self.fault_latched = True
                self.fault_count = faults
                self.event_count = count
                status = data.get("status", "")
                if status == "calibrated":
                    self.reference_invalidated = False
                fault = data.get("illumination_fault", False)
                text = data.get("message") or ("ინსპექცია მიმდინარეობს" if status == "running" else status)
                if self.latched:
                    text = f"საეჭვო უბანი — გადაამოწმეთ • მოვლენები: {count}"
                if fault or self.fault_latched:
                    text = f"გადაღების პრობლემა ან ფართო ცვლილება — გადაამოწმეთ • ინტერვალები: {faults}"
                if status == "error":
                    text = "შეცდომა: " + data.get("message", "")
                color = "#ffc9c9" if self.latched or status == "error" else ("#ffdda5" if fault or self.fault_latched else "#dce8f0")
                self.banner.configure(text=text, bg=color)
                is_camera = data.get("source", {}).get("is_camera", isinstance(self.config.source, int))
                actual = data.get("source", {})
                width, height = actual.get("width", 0), actual.get("height", 0)
                warning_text = " ".join(data.get("warnings", []))
                if is_camera and width and height and (width, height) != (self.config.camera_width, self.config.camera_height):
                    if self.vars["mm_per_px_x"].get() or self.vars["mm_per_px_y"].get():
                        self.clear_physical_scale()
                    self.notice.set(f"კამერამ მოგვცა {width}×{height}, მოთხოვნილი იყო {self.config.camera_width}×{self.config.camera_height}; მმ მასშტაბი უცნობია.")
                elif "Physical scale cleared" in warning_text:
                    self.clear_physical_scale()
                    self.notice.set("კამერის ზომა შეიცვალა — მმ მასშტაბი თავიდან გაზომეთ.")
                elif any(word in warning_text for word in ("MP4", "JPG could not", "write failed", "encoder unavailable")):
                    self.notice.set("ჩანაწერის პრობლემა — დეტალები იხილეთ „ჩანაწერებში“.")
                elif "Pre-event buffer shortened" in warning_text:
                    self.notice.set("მეხსიერების ლიმიტმა მოვლენამდელი ჩანაწერი შეამცირა.")
                if "capture_fps" in data and is_camera:
                    age = float(data.get("frame_age_ms", 0)) + max(0, time.perf_counter() - data.get("_queued_at", time.perf_counter())) * 1000
                    if status == "preview":
                        self.stats.set(f"კამერა {data['capture_fps']:.1f} კადრი/წმ • {width}×{height} • მიღებიდან {age:.0f} მწმ • ინსპექცია/ჩაწერა გამორთულია")
                    else:
                        dropped = data.get('dropped_frames', 0)
                        caution = " • დაფარვა არასრულია" if dropped else ""
                        self.stats.set(f"კამერა {data['capture_fps']:.1f} კადრი/წმ • შემოწმებული {data.get('fps', 0):.1f} • {width}×{height} • მიღებიდან {age:.0f} მწმ • გამოტოვებული {dropped}{caution}")
                elif "fps" in data:
                    self.stats.set(f"კადრი {data.get('frame_index', 0)} • ვიდეოს დრო {data.get('source_time_s', 0):.2f} წმ • შემოწმებული {data.get('fps', 0):.1f} კადრი/წმ")
                elif data.get("message"):
                    self.stats.set(data["message"])
        if newest_frame is not None:
            self.frame = newest_frame
            self.draw()
        if self.closing and not self.busy():
            self.root.destroy()
            return
        self.root.after(50, self.poll)

    def close(self):
        if self.busy():
            self.closing = True
            self.stop()
        else:
            self.root.destroy()


def launch_ui(config: Config, config_path: Path):
    root = tk.Tk()
    OperatorUI(root, config, config_path)
    root.mainloop()
