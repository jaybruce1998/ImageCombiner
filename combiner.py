import os
import random
import threading
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from torchvision import transforms as T

# ----------------------
# Config
# ----------------------
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 512
STRENGTH = 0.6
GUIDANCE_SCALE = 7.5

# ----------------------
# Global pipeline (initialized once)
# ----------------------
pipe = None

def init_pipeline():
    global pipe
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        safety_checker=None
    ).to(DEVICE, dtype=torch.float16 if DEVICE == "cuda" else torch.float32)

# ----------------------
# Helpers
# ----------------------
def load_image(path, size):
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.CenterCrop(min(img.size)),
        T.Resize((size, size), interpolation=Image.LANCZOS)
    ])
    return transform(img)

def make_centered_canvas_image(pil_img, canvas_w, canvas_h):
    if canvas_w < 2 or canvas_h < 2:
        return None
    img = pil_img.copy()
    img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (211, 211, 211))
    paste_x = (canvas_w - img.width) // 2
    paste_y = (canvas_h - img.height) // 2
    canvas.paste(img, (paste_x, paste_y))
    return canvas

def draw_on_canvas(canvas_widget, pil_img, label_text=None):
    w = canvas_widget.winfo_width()
    h = canvas_widget.winfo_height()
    if w < 2 or h < 2:
        return
    if pil_img:
        composed = make_centered_canvas_image(pil_img, w, h)
    else:
        composed = Image.new("RGB", (w, h), (211, 211, 211))
    tk_img = ImageTk.PhotoImage(composed)
    canvas_widget.delete("IMG")
    canvas_widget.create_image(w//2, h//2, image=tk_img, anchor="center", tags="IMG")
    if label_text and pil_img is None:
        canvas_widget.create_text(10, 10, anchor="nw", text=label_text, tags="LABEL")
    canvas_widget.photo_ref = tk_img

def random_image_from_dir(directory, size=IMAGE_SIZE):
    """Return a random loaded PIL.Image from the directory, or None."""
    if not os.path.isdir(directory):
        return None
    files = [f for f in os.listdir(directory) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    if not files:
        return None
    path = os.path.join(directory, random.choice(files))
    return load_image(path, size)

# ----------------------
# Blending Function
# ----------------------
def run_blending(img1, img2, iterations, outdir, alpha, prompt, update_status, update_preview):
    os.makedirs(outdir, exist_ok=True)

    curA = img1.copy()
    curB = img2.copy()

    for i in range(iterations):
        blend_alpha = max(0.0, min(1.0, alpha + (random.random() - 0.5) * 0.1))
        blended = Image.blend(curA, curB, blend_alpha)

        update_status(f"Iteration {i+1}/{iterations}...")
        result = pipe(
            prompt=prompt,
            image=blended,
            strength=STRENGTH,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=30,
        ).images[0]

        out_path = os.path.join(outdir, f"iter_{i+1:03d}.png")
        result.save(out_path)

        update_preview(result)

        if random.random() < 0.5:
            curA = result
        else:
            curB = result

    update_status("Done!")

# ----------------------
# GUI
# ----------------------
class ImageBlenderGUI:
    def __init__(self, master):
        self.master = master
        master.title("AI Image Combiner")
        master.minsize(384, 384)

        # layout: top(images), mid(controls & prompt), bottom(status+run)
        master.rowconfigure(0, weight=3)
        master.rowconfigure(1, weight=2)
        master.rowconfigure(2, weight=0)
        master.columnconfigure(0, weight=1)

        # Top frame: 3 equal columns (image1, image2, preview)
        self.top_frame = tk.Frame(master)
        self.top_frame.grid(row=0, column=0, sticky="nsew")
        self.top_frame.rowconfigure(0, weight=1)
        for c in range(3):
            self.top_frame.columnconfigure(c, weight=1, minsize=128)

        # Canvas widgets
        self.img1_canvas = tk.Canvas(self.top_frame, bg="lightgray", bd=1, relief="solid")
        self.img1_canvas.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5,0))
        self.img1_canvas.bind("<Button-1>", lambda e: self.select_image(1))
        draw_on_canvas(self.img1_canvas, None, label_text="Image 1")

        self.img2_canvas = tk.Canvas(self.top_frame, bg="lightgray", bd=1, relief="solid")
        self.img2_canvas.grid(row=0, column=1, sticky="nsew", padx=5, pady=(5,0))
        self.img2_canvas.bind("<Button-1>", lambda e: self.select_image(2))
        draw_on_canvas(self.img2_canvas, None, label_text="Image 2")

        self.preview_canvas = tk.Canvas(self.top_frame, bg="lightgray", bd=1, relief="solid")
        self.preview_canvas.grid(row=0, column=2, sticky="nsew", padx=5, pady=(5,0))
        draw_on_canvas(self.preview_canvas, None, label_text="Preview")

        # Clear buttons
        self.clear1_btn = tk.Button(self.top_frame, text="Clear", command=lambda: self.clear_image(1))
        self.clear1_btn.grid(row=1, column=0, pady=(0,5))
        self.clear2_btn = tk.Button(self.top_frame, text="Clear", command=lambda: self.clear_image(2))
        self.clear2_btn.grid(row=1, column=1, pady=(0,5))

        # Redraw on resize
        self.img1_canvas.bind("<Configure>", lambda e: self._on_canvas_configure(1))
        self.img2_canvas.bind("<Configure>", lambda e: self._on_canvas_configure(2))
        self.preview_canvas.bind("<Configure>", lambda e: self._on_canvas_configure(3))

        # Mid frame: controls + prompt
        self.mid_frame = tk.Frame(master)
        self.mid_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.mid_frame.columnconfigure(0, weight=0)
        self.mid_frame.columnconfigure(1, weight=1)
        self.mid_frame.rowconfigure(3, weight=1)

        tk.Label(self.mid_frame, text="Iterations:").grid(row=0, column=0, sticky="e")
        self.iterations_var = tk.IntVar(value=20)
        tk.Entry(self.mid_frame, textvariable=self.iterations_var).grid(row=0, column=1, sticky="ew")

        tk.Label(self.mid_frame, text="Alpha (0..1):").grid(row=1, column=0, sticky="e")
        self.alpha_var = tk.DoubleVar(value=0.5)
        tk.Entry(self.mid_frame, textvariable=self.alpha_var).grid(row=1, column=1, sticky="ew")

        tk.Label(self.mid_frame, text="Output Directory:").grid(row=2, column=0, sticky="e")
        self.outdir_var = tk.StringVar(value="outputs")
        self.outdir_label = tk.Label(self.mid_frame, textvariable=self.outdir_var, fg="blue", cursor="hand2")
        self.outdir_label.grid(row=2, column=1, sticky="w")
        self.outdir_label.bind("<Button-1>", lambda e: self.pick_directory())

        tk.Label(self.mid_frame, text="Prompt:").grid(row=3, column=0, sticky="ne")
        self.prompt_text = tk.Text(self.mid_frame, wrap="word")
        self.prompt_text.insert("1.0", "photorealistic")
        self.prompt_text.grid(row=3, column=1, sticky="nsew", padx=(0,5))

        # Bottom frame: status + run
        self.bottom_frame = tk.Frame(master)
        self.bottom_frame.grid(row=2, column=0, sticky="ew", pady=5)
        self.status_label = tk.Label(self.bottom_frame, text="Idle", fg="blue")
        self.status_label.pack(side="left", padx=5)
        self.run_btn = tk.Button(self.bottom_frame, text="Run", command=self.run)
        self.run_btn.pack(side="right", padx=5)

        # Store loaded images
        self.img_objects = [None, None]
        self.latest_preview_img = None

    # canvas resize handler
    def _on_canvas_configure(self, which):
        if which == 1 and self.img_objects[0]:
            draw_on_canvas(self.img1_canvas, self.img_objects[0])
        elif which == 2 and self.img_objects[1]:
            draw_on_canvas(self.img2_canvas, self.img_objects[1])
        elif which == 3 and self.latest_preview_img is not None:
            draw_on_canvas(self.preview_canvas, self.latest_preview_img)

    # Clear buttons
    def clear_image(self, index):
        self.img_objects[index - 1] = None
        canvas = self.img1_canvas if index == 1 else self.img2_canvas
        label_text = "Image 1" if index == 1 else "Image 2"
        draw_on_canvas(canvas, None, label_text=label_text)

    # UI actions
    def select_image(self, index):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")])
        if not file_path:
            return
        img = load_image(file_path, IMAGE_SIZE)
        self.img_objects[index - 1] = img
        canvas = self.img1_canvas if index == 1 else self.img2_canvas
        draw_on_canvas(canvas, img)

    def pick_directory(self):
        dir_path = filedialog.askdirectory()
        if dir_path:
            self.outdir_var.set(dir_path)

    def update_status(self, msg):
        self.status_label.config(text=msg)
        self.master.update_idletasks()

    def update_preview(self, pil_img):
        self.latest_preview_img = pil_img
        draw_on_canvas(self.preview_canvas, pil_img)

    def run(self):
        outdir = self.outdir_var.get()
        img1 = self.img_objects[0] or random_image_from_dir(outdir)
        img2 = self.img_objects[1] or random_image_from_dir(outdir)

        if img1 is None or img2 is None:
            self.update_status("Please select or provide images in output directory.")
            return

        iterations = self.iterations_var.get()
        alpha = self.alpha_var.get()
        prompt = self.prompt_text.get("1.0", "end").strip()

        self.update_status("Starting...")
        threading.Thread(
            target=run_blending,
            args=(img1, img2, iterations, outdir, alpha, prompt, self.update_status, self.update_preview),
            daemon=True
        ).start()

# ----------------------
# Run GUI
# ----------------------
if __name__ == "__main__":
    init_pipeline()
    root = tk.Tk()
    app = ImageBlenderGUI(root)
    root.mainloop()
