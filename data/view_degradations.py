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

# ── Layout constants — one number drives viewer and both export formats ───────
_FS  = 40   # font size (PIL px)
_PAD = 4    # gap between cells (px)


def _pil_font():
    try:
        if _tnr_ttf:
            return ImageFont.truetype(_tnr_ttf, _FS)
    except Exception:
        pass
    return ImageFont.load_default()


def load_image(raw):
    return Image.open(io.BytesIO(raw[()].tobytes()))


# ── Shared grid geometry ──────────────────────────────────────────────────────

def _geometry(sel, lvls, iw, ih):
    font  = _pil_font()
    col_h = _FS + _PAD * 2
    row_w = font.getbbox(max(sel, key=len))[2] + _PAD * 4
    n_r, n_c = len(sel), len(lvls)
    out_w = row_w + n_c * iw + (n_c - 1) * _PAD
    out_h = col_h + n_r * ih + (n_r - 1) * _PAD
    return dict(font=font, col_h=col_h, row_w=row_w,
                n_r=n_r, n_c=n_c, out_w=out_w, out_h=out_h,
                iw=iw, ih=ih, sel=sel, lvls=lvls)


# ── Single raster renderer — viewer + PNG export both use this ────────────────

def _render_grid(g, grid):
    out = Image.new("RGB", (g["out_w"], g["out_h"]), (255, 255, 255))
    dr  = ImageDraw.Draw(out)

    for c, lvl in enumerate(g["lvls"]):
        cx = g["row_w"] + c * (g["iw"] + _PAD) + g["iw"] // 2
        dr.text((cx, g["col_h"] // 2), lvl.replace("level_", "L"),
                fill="black", anchor="mm", font=g["font"])

    for r, (name, row) in enumerate(zip(g["sel"], grid)):
        y0 = g["col_h"] + r * (g["ih"] + _PAD)
        tmp = Image.new("RGB", (g["ih"], g["row_w"]), (255, 255, 255))
        ImageDraw.Draw(tmp).text((g["ih"] // 2, g["row_w"] // 2), name,
                                  fill="black", anchor="mm", font=g["font"])
        out.paste(tmp.rotate(90, expand=True), (0, y0))
        for c, img in enumerate(row):
            x0 = g["row_w"] + c * (g["iw"] + _PAD)
            if img is not None:
                out.paste(img.convert("RGB"), (x0, y0))
            else:
                dr.rectangle([x0, y0, x0 + g["iw"] - 1, y0 + g["ih"] - 1],
                             fill=(240, 240, 240))
                dr.text((x0 + g["iw"] // 2, y0 + g["ih"] // 2), "N/A",
                        fill=(160, 160, 160), anchor="mm", font=g["font"])

    return out


# ── App ───────────────────────────────────────────────────────────────────────

def show(data_dir):
    data_dir = Path(data_dir)
    h5_files = sorted(data_dir.glob("*.h5"))
    if not h5_files:
        print(f"No .h5 files found in {data_dir}")
        return

    names = [f.stem for f in h5_files]

    root = tk.Tk()
    root.title("Degradation Viewer")
    root.geometry("1400x780")

    state = {"files": {}, "selected": [], "levels": [], "keys": [], "idx": 0}
    check_vars = {}
    _photo = [None]   # ImageTk reference — must outlive draw()

    def get_file(name):
        if name not in state["files"]:
            state["files"][name] = h5py.File(data_dir / f"{name}.h5", "r")
        return state["files"][name]

    def refresh_meta():
        sel = state["selected"]
        if not sel:
            state["levels"] = []
            state["keys"] = []
            return
        f = get_file(sel[0])
        state["levels"] = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
        state["keys"] = sorted(f[state["levels"][0]].keys())
        state["idx"] = min(state["idx"], max(0, len(state["keys"]) - 1))

    def _load_grid():
        sel, lvls = state["selected"], state["levels"]
        key = state["keys"][state["idx"]]
        iw = ih = None
        grid = []
        for name in sel:
            f = get_file(name)
            row = []
            for lvl in lvls:
                try:
                    img = load_image(f[lvl][key])
                    if iw is None:
                        iw, ih = img.size
                    row.append(img)
                except Exception:
                    row.append(None)
            grid.append(row)
        return grid, iw, ih

    title_var = tk.StringVar()

    def draw():
        sel = state["selected"]
        if not sel or not state["keys"]:
            view.delete("all")
            return
        key = state["keys"][state["idx"]]
        title_var.set(f"{key}  [{state['idx'] + 1} / {len(state['keys'])}]")

        grid, iw, ih = _load_grid()
        if iw is None:
            return

        g = _geometry(sel, state["levels"], iw, ih)
        pil_img = _render_grid(g, grid)

        cw = view.winfo_width() or 1400
        ch = view.winfo_height() or 700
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

    def on_selection_change():
        state["selected"] = [n for n in names if check_vars[n].get()]
        refresh_meta()
        draw()

    def step(delta):
        if not state["keys"]:
            return
        state["idx"] = (state["idx"] + delta) % len(state["keys"])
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
        for f in state["files"].values():
            try:
                f.close()
            except Exception:
                pass
        root.destroy()

    # ── Export ────────────────────────────────────────────────────────────────

    def _png_export(path):
        sel = state["selected"]
        if not sel or not state["keys"]:
            return
        grid, iw, ih = _load_grid()
        if iw is None:
            return
        _render_grid(_geometry(sel, state["levels"], iw, ih), grid).save(path)
        print(f"Saved: {path}")

    def _svg_export(path):
        import base64, html as _html
        sel = state["selected"]
        if not sel or not state["keys"]:
            return
        grid, iw, ih = _load_grid()
        if iw is None:
            return
        g = _geometry(sel, state["levels"], iw, ih)
        fa = f'font-family="Times New Roman, serif" font-size="{_FS}"'
        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg"'
            f' xmlns:xlink="http://www.w3.org/1999/xlink"'
            f' width="{g["out_w"]}" height="{g["out_h"]}"'
            f' viewBox="0 0 {g["out_w"]} {g["out_h"]}">',
            f'<rect width="{g["out_w"]}" height="{g["out_h"]}" fill="white"/>',
        ]
        for c, lvl in enumerate(g["lvls"]):
            cx = g["row_w"] + c * (g["iw"] + _PAD) + g["iw"] // 2
            lines.append(f'<text x="{cx}" y="{g["col_h"] // 2}" {fa}'
                         f' text-anchor="middle" dominant-baseline="middle">'
                         f'{_html.escape(lvl.replace("level_", "L"))}</text>')
        for r, (name, row) in enumerate(zip(g["sel"], grid)):
            y0 = g["col_h"] + r * (g["ih"] + _PAD)
            cx, cy = g["row_w"] // 2, y0 + g["ih"] // 2
            lines.append(f'<text x="{cx}" y="{cy}" {fa}'
                         f' text-anchor="middle" dominant-baseline="middle"'
                         f' transform="rotate(-90,{cx},{cy})">'
                         f'{_html.escape(name)}</text>')
            for c, img in enumerate(row):
                x0 = g["row_w"] + c * (g["iw"] + _PAD)
                if img is not None:
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="PNG", compress_level=6)
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    lines.append(f'<image x="{x0}" y="{y0}"'
                                 f' width="{g["iw"]}" height="{g["ih"]}"'
                                 f' href="data:image/png;base64,{b64}"'
                                 f' image-rendering="pixelated"/>')
                else:
                    lines.append(f'<rect x="{x0}" y="{y0}"'
                                 f' width="{g["iw"]}" height="{g["ih"]}" fill="#f0f0f0"/>')
                    lines.append(f'<text x="{x0 + g["iw"] // 2}" y="{y0 + g["ih"] // 2}"'
                                 f' {fa} fill="#a0a0a0" text-anchor="middle"'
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

    # ── Widgets ───────────────────────────────────────────────────────────────

    top = ttk.Frame(root, padding=(10, 7))
    top.pack(side=tk.TOP, fill=tk.X)

    ttk.Label(top, text="Datasets:").pack(side=tk.LEFT, padx=(0, 8))
    for name in names:
        var = tk.BooleanVar(value=(name == names[0]))
        check_vars[name] = var
        ttk.Checkbutton(top, text=name, variable=var,
                        command=on_selection_change).pack(side=tk.LEFT, padx=5)

    ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=12, pady=3)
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

    on_selection_change()
    root.mainloop()


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data/degraded_SaintGall"
    show(d)
