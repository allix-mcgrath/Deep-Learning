import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw

# --- Load the trained weights saved from the training script --- #
params = np.load("mlp_weights.npz")
W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]


def predict(x):
    """x: (784, 1) array scaled to 0-1. Returns 10 probabilities."""
    Z1 = W1.dot(x) + b1
    A1 = np.maximum(0, Z1)
    Z2 = W2.dot(A1) + b2
    e = np.exp(Z2 - Z2.max())
    return (e / e.sum()).flatten()


def preprocess(img):
    """Turn the 280x280 drawing into an MNIST-style 28x28 input.
    MNIST digits are scaled to fit a 20x20 box, then centred by
    centre of mass inside the 28x28 image."""
    bbox = img.getbbox()
    if bbox is None:
        return None  # nothing drawn
    digit = img.crop(bbox)

    w, h = digit.size
    scale = 20.0 / max(w, h)
    digit = digit.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)

    canvas28 = Image.new("L", (28, 28), 0)
    canvas28.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

    arr = np.array(canvas28, dtype=np.float64) / 255.0
    ys, xs = np.indices(arr.shape)
    total = arr.sum()
    cy, cx = (arr * ys).sum() / total, (arr * xs).sum() / total
    arr = np.roll(arr, (round(13.5 - cy), round(13.5 - cx)), axis=(0, 1))

    return arr.reshape(784, 1)


class App:
    SIZE = 280
    BRUSH = 12

    def __init__(self, root):
        root.title("Draw a digit")
        self.canvas = tk.Canvas(root, width=self.SIZE, height=self.SIZE, bg="black", cursor="cross")
        self.canvas.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

        self.image = Image.new("L", (self.SIZE, self.SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.result = tk.Label(root, text="Draw a digit", font=("Arial", 20))
        self.result.grid(row=1, column=0, columnspan=2)
        self.probs = tk.Label(root, text="", font=("Consolas", 9), justify="left")
        self.probs.grid(row=2, column=0, columnspan=2)

        tk.Button(root, text="Clear", command=self.clear).grid(row=3, column=0, pady=10)
        tk.Button(root, text="Predict", command=self.guess).grid(row=3, column=1, pady=10)

        self.last = None
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.release)

    def paint(self, event):
        r = self.BRUSH
        x, y = event.x, event.y
        # Draw on the visible canvas and the hidden PIL image together
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        if self.last:
            self.canvas.create_line(*self.last, x, y, fill="white", width=2 * r)
            self.draw.line([*self.last, x, y], fill=255, width=2 * r)
        self.last = (x, y)

    def release(self, event):
        self.last = None
        self.guess()  # live prediction when you lift the mouse

    def guess(self):
        x = preprocess(self.image)
        if x is None:
            self.result.config(text="Draw a digit")
            self.probs.config(text="")
            return
        p = predict(x)
        self.result.config(text=f"Prediction: {p.argmax()}  ({p.max() * 100:.0f}%)")
        self.probs.config(text="\n".join(f"{i}: {'█' * int(v * 30)} {v * 100:.1f}%" for i, v in enumerate(p)))

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, self.SIZE, self.SIZE], fill=0)
        self.result.config(text="Draw a digit")
        self.probs.config(text="")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()