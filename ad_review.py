"""Mark printed ads on a local preview before saving the page."""
from math import ceil, floor
import tkinter as tk

from PIL import Image, ImageDraw, ImageTk


class ReviewCancelled(Exception):
    pass


class ReviewUnavailable(RuntimeError):
    pass


def mask_ads(page, rectangles, preview_size):
    output = page.copy()
    scale_x = page.width / preview_size[0]
    scale_y = page.height / preview_size[1]
    drawn = ImageDraw.Draw(output)
    for left, top, right, bottom in rectangles:
        drawn.rectangle((floor(left * scale_x), floor(top * scale_y),
                         ceil(right * scale_x) - 1, ceil(bottom * scale_y) - 1), fill="white")
    return output


class PrintedAdReview:
    def __enter__(self):
        try:
            self.window = tk.Tk()
        except tk.TclError:
            raise ReviewUnavailable("Sakshi printed-ad review requires a desktop display.") from None
        self.window.withdraw()
        return self

    def __exit__(self, *_):
        self.window.destroy()

    def review(self, page, title):
        window = self.window
        window.title(title)
        preview = page.copy()
        preview.thumbnail((min(window.winfo_screenwidth() - 100, 1500), window.winfo_screenheight() - 170))
        photo = ImageTk.PhotoImage(preview)
        panel = tk.Frame(window)
        panel.pack()
        tk.Label(panel, text="Drag a box over each printed ad, then approve the page.").pack(pady=6)
        canvas = tk.Canvas(panel, width=preview.width, height=preview.height, cursor="crosshair", highlightthickness=0)
        canvas.pack()
        canvas.create_image(0, 0, image=photo, anchor="nw")
        boxes = []
        draft = None
        start = None
        decision = tk.StringVar(window)

        def begin(event):
            nonlocal start, draft
            start = (event.x, event.y)
            draft = canvas.create_rectangle(*start, *start, outline="#c00000", width=2, fill="white", stipple="gray25")

        def move(event):
            if start is not None:
                canvas.coords(draft, *start, max(0, min(preview.width, event.x)),
                              max(0, min(preview.height, event.y)))

        def finish(event):
            nonlocal start, draft
            if start is None:
                return
            move(event)
            x0, y0, x1, y1 = canvas.coords(draft)
            if abs(x1 - x0) >= 2 and abs(y1 - y0) >= 2:
                boxes.append((draft, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))))
            else:
                canvas.delete(draft)
            start = draft = None

        def undo():
            if boxes:
                canvas.delete(boxes.pop()[0])

        canvas.bind("<Button-1>", begin)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", finish)
        buttons = tk.Frame(panel)
        buttons.pack(pady=6)
        tk.Button(buttons, text="Undo box", command=undo).pack(side="left", padx=4)
        tk.Button(buttons, text="Approve page", command=lambda: decision.set("approve")).pack(side="left", padx=4)
        tk.Button(buttons, text="Cancel Sakshi run", command=lambda: decision.set("cancel")).pack(side="left", padx=4)
        window.protocol("WM_DELETE_WINDOW", lambda: decision.set("cancel"))
        window.deiconify()
        window.lift()
        window.wait_variable(decision)
        panel.destroy()
        window.withdraw()
        if decision.get() != "approve":
            raise ReviewCancelled
        return mask_ads(page, [rectangle for _, rectangle in boxes], preview.size)
