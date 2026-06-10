import io
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import h5py
from PIL import Image, ImageDraw, ImageFont, ImageTk

import glob as _glob

_tnr_ttf = next(iter(sorted(_glob.glob(
    "/nix/store/*-corefonts-*/share/fonts/truetype/Times_New_Roman.ttf"
))), None)

_FS    = 40
_PAD   = 4
_LEVEL = "level_10"


def _pil_font():
    try:
        if _tnr_ttf:
            return ImageFont.truetype(_tnr_ttf, _FS)
    except Exception:
        pass
    return ImageFont.load_default()


def load_image(raw):
    return Image.open(io.BytesIO(raw[()].tobytes()))


def _render(names, images):
    font  = _pil_font()
    col_h = _FS + _PAD * 2

    iw = ih = None
    for img in images:
        if img is not None:
            iw, ih = img.size
            break
    if iw is None:
        return None

    n     = len(names)
    out_w = n * iw + (n - 1) * _PAD
    out_h = col_h + ih
    out   = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    dr    = ImageDraw.Draw(out)

    for c, (name, img) in enumerate(zip(names, images)):
        x0 = c * (iw + _PAD)
        cx = x0 + iw // 2
        dr.text((cx, col_h // 2), name, fill="black", anchor="mm", font=font)
        if img is not None:
            out.paste(img.convert("RGB"), (x0, col_h))
        else:
            dr.rectangle([x0, col_h, x0 + iw - 1, col_h + ih - 1], fill=(240, 240, 240))
            dr.text((cx, col_h + ih // 2), "N/A",
                    fill=(160, 160, 160), anchor="mm", font=font)

    return out


def show(data_dir, gt_dir=None):
    data_dir = Path(data_dir)
    h5_files = sorted(data_dir.glob("*.h5"))
    if not h5_files:
        print(f"No .h5 files found in {data_dir}")
        return

    if gt_dir is None:
        gt_dir = data_dir.parent / f"synthetic_{data_dir.name.split('_', 1)[1]}_undertext"
    gt_dir = Path(gt_dir)

    _order = ["dilation", "rotation", "overtext", "blur", "noise", "erosion"]
    names = sorted([f.stem for f in h5_files], key=lambda n: _order.index(n) if n in _order else len(_order))
    files = {n: h5py.File(data_dir / f"{n}.h5", "r") for n in names}

    keys = []
    for n in names:
        if _LEVEL in files[n]:
            keys = sorted(files[n][_LEVEL].keys())
            break
    if not keys:
        print(f"No keys found at {_LEVEL}")
        return

    state  = {"idx": 0}
    _photo = [None]

    root = tk.Tk()
    root.title("L10 Viewer")
    root.geometry("1400x600")

    title_var = tk.StringVar()

    def draw():
        key = keys[state["idx"]]
        title_var.set(f"{key}  [{state['idx'] + 1} / {len(keys)}]")

        gt_path = gt_dir / f"{key}.png"
        try:
            gt_img = Image.open(gt_path)
        except Exception:
            gt_img = None

        images = [gt_img]
        for n in names:
            try:
                images.append(load_image(files[n][_LEVEL][key]))
            except Exception:
                images.append(None)

        pil_img = _render(["GT"] + names, images)
        if pil_img is None:
            return

        cw = view.winfo_width() or 1400
        ch = view.winfo_height() or 500
        scale = min(cw / pil_img.width, ch / pil_img.height)
        if scale < 1.0:
            pil_img = pil_img.resize(
                (max(1, int(pil_img.width * scale)),
                 max(1, int(pil_img.height * scale))),
                Image.LANCZOS,
            )

        _photo[0] = ImageTk.PhotoImage(pil_img)
        view.delete("all")
        view.create_image(cw // 2, ch // 2, anchor="center", image=_photo[0])

    def step(delta):
        state["idx"] = (state["idx"] + delta) % len(keys)
        draw()

    def on_key(event):
        if event.keysym == "Right":
            step(1)
        elif event.keysym == "Left":
            step(-1)
        elif event.keysym.lower() == "q":
            on_close()

    def on_scroll(event):
        if event.num == 4 or event.delta > 0:
            step(-1)
        elif event.num == 5 or event.delta < 0:
            step(1)

    def on_close():
        for f in files.values():
            try:
                f.close()
            except Exception:
                pass
        root.destroy()

    def _current_frame():
        key = keys[state["idx"]]
        gt_path = gt_dir / f"{key}.png"
        try:
            gt_img = Image.open(gt_path)
        except Exception:
            gt_img = None
        images = [gt_img]
        for n in names:
            try:
                images.append(load_image(files[n][_LEVEL][key]))
            except Exception:
                images.append(None)
        return _render(["GT"] + names, images)

    def _png_export(path):
        img = _current_frame()
        if img:
            img.save(path)
            print(f"Saved: {path}")

    def _svg_export(path):
        import base64, html as _html
        img = _current_frame()
        if img is None:
            return
        key    = keys[state["idx"]]
        col_h  = _FS + _PAD * 2
        iw, ih = img.size  # full composite — rebuild per-cell geometry instead
        font   = _pil_font()
        all_names = ["GT"] + names
        gt_path = gt_dir / f"{key}.png"
        cell_images = []
        try:
            cell_images.append(Image.open(gt_path))
        except Exception:
            cell_images.append(None)
        for n in names:
            try:
                cell_images.append(load_image(files[n][_LEVEL][key]))
            except Exception:
                cell_images.append(None)
        ciw = cih = None
        for ci in cell_images:
            if ci is not None:
                ciw, cih = ci.size
                break
        if ciw is None:
            return
        n      = len(all_names)
        out_w  = n * ciw + (n - 1) * _PAD
        out_h  = col_h + cih
        fa     = f'font-family="Times New Roman, serif" font-size="{_FS}"'
        lines  = [
            '<?xml version="1.0" encoding="utf-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg"'
            f' xmlns:xlink="http://www.w3.org/1999/xlink"'
            f' width="{out_w}" height="{out_h}"'
            f' viewBox="0 0 {out_w} {out_h}">',
            f'<rect width="{out_w}" height="{out_h}" fill="white"/>',
        ]
        for c, (name, ci) in enumerate(zip(all_names, cell_images)):
            x0 = c * (ciw + _PAD)
            cx = x0 + ciw // 2
            lines.append(f'<text x="{cx}" y="{col_h // 2}" {fa}'
                         f' text-anchor="middle" dominant-baseline="middle">'
                         f'{_html.escape(name)}</text>')
            if ci is not None:
                buf = io.BytesIO()
                ci.convert("RGB").save(buf, format="PNG", compress_level=6)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                lines.append(f'<image x="{x0}" y="{col_h}"'
                             f' width="{ciw}" height="{cih}"'
                             f' href="data:image/png;base64,{b64}"'
                             f' image-rendering="pixelated"/>')
            else:
                lines.append(f'<rect x="{x0}" y="{col_h}"'
                             f' width="{ciw}" height="{cih}" fill="#f0f0f0"/>')
                lines.append(f'<text x="{cx}" y="{col_h + cih // 2}" {fa}'
                             f' fill="#a0a0a0" text-anchor="middle"'
                             f' dominant-baseline="middle">N/A</text>')
        lines.append("</svg>")
        Path(path).write_text("\n".join(lines), encoding="utf-8")
        print(f"Saved: {path}")

    def export_image():
        type_var = tk.StringVar()
        path = filedialog.asksaveasfilename(
            defaultextension="",
            filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg")],
            typevariable=type_var,
            title="Save figure",
        )
        if not path:
            return
        sel_ext = {"PNG image": ".png", "SVG vector": ".svg"}.get(type_var.get(), "")
        p = Path(path)
        if sel_ext and p.suffix.lower() != sel_ext:
            path = str(p.with_suffix(sel_ext))
        if Path(path).suffix.lower() == ".svg":
            _svg_export(path)
        else:
            _png_export(path)

    top = ttk.Frame(root, padding=(10, 7))
    top.pack(side=tk.TOP, fill=tk.X)
    ttk.Label(top, textvariable=title_var).pack(side=tk.LEFT)
    ttk.Label(top, text="  ← → or scroll to cycle",
              foreground="gray").pack(side=tk.LEFT)
    ttk.Button(top, text="Save image…", command=export_image).pack(side=tk.RIGHT, padx=4)

    view = tk.Canvas(root, bg="white")
    view.pack(fill=tk.BOTH, expand=True)

    root.bind("<Key>", on_key)
    root.bind("<Button-4>", on_scroll)
    root.bind("<Button-5>", on_scroll)
    root.bind("<MouseWheel>", on_scroll)
    view.bind("<Configure>", lambda e: draw())
    root.protocol("WM_DELETE_WINDOW", on_close)

    root.mainloop()


if __name__ == "__main__":
    d  = sys.argv[1] if len(sys.argv) > 1 else "data/degraded_SaintGall"
    gt = sys.argv[2] if len(sys.argv) > 2 else None
    show(d, gt)
