# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jonathan Colledge
"""Photo Library desktop — a catalog of photos that stay where they are on disk.

Folders are added, never moved: the app only reads the photos (EXIF, thumbnails, AI) and keeps what it learns in
its own SQLite catalog, so it cannot change or delete a photo. Browse by the folder tree as it is on disk or by
the date each photo was taken; filter by rating, tags, people and any EXIF value; save filters as virtual folders;
rate and tag many photos at once; send a selection to RAW Demosaic (open, or batch with a settings file) or to
PANOSTITCH.

As in the RAW Demosaic and PANOSTITCH desktop apps, heavy work runs on one worker thread that talks to the UI only
through a queue the Tk loop drains every 50 ms. Grid thumbnails are decoded on a few reader threads the same way,
and the grid draws only the cells on screen, so a library of any size scrolls smoothly.
"""
import calendar
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from collections import OrderedDict, defaultdict
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageTk

import focuspoints as FP
import photolibrary_ai as AI
import photolibrary_catalog as L

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = os.name == 'nt'
UI_FONT, MONO_FONT = ('Segoe UI', 'Consolas') if WINDOWS else ('DejaVu Sans', 'DejaVu Sans Mono')
SETTINGS_PATH = os.path.join(HERE, 'photolibrary_settings.json' if WINDOWS else 'photolibrary_settings_linux.json')
APP = 'Photo Library'
DEFAULT_PANOSTITCH = os.path.normpath(os.path.join(L.APP_ROOT, '..', 'panoramamaker', 'desktop'))
PANO_EXTS = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.jfif')
CTRL, SHIFT = 0x4, 0x1

C = dict(bg='#121417', card='#1d2025', card2='#252930', text='#e2e5ea', muted='#9aa3ad', border='#353b44',
         input='#15181c', accent='#ff6e55', accent_hover='#ff8670', ok='#a5d6a7', err='#ef9a9a', info='#80deea',
         warn='#ffd98a', track='#2c3138', checker='#262a30', star_off='#3d434c')

ZOOMS = [96, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1024, 0]   # cell width; 0 = one photo filling the view
FOCUS_MIN = 512    # focus points are drawn on photos shown bigger than this (px on the long side)
FOCUS_STYLE = {'focus': ('#ff3b30', 2), 'af': (C['warn'], 1), 'face': (C['info'], 1)}   # colour, line width
RATING_FILTER = [('Any', None), ('Unrated', 'unrated'), ('1★ or more', 1), ('2★ or more', 2), ('3★ or more', 3),
                 ('4★ or more', 4), ('5★', 5)]
THUMB_MODES = [('Embedded preview if 1024 px or more, else RCD', 1024), ('Embedded preview if 512 px or more, else RCD', 512),
               ('Any embedded preview, else RCD', 1), ('Always RCD demosaic', None)]
THUMB_FORMAT_LABELS = [('AVIF — about half the size of JPEG', 'avif'), ('WebP — about a third smaller than JPEG', 'webp'), ('JPEG — as before', 'jpeg')]
GPS_FILTER = [('Any', None), ('With GPS', True), ('Without GPS', False)]
KIND_FILTER = [('Any', None), ('RAW (any)', 'raw'), ('Not RAW', 'image')]   # + each catalogued file type
SEARCH_MODES = ['Keywords', 'Meaning (AI)']


def wheel_delta(e):
    """Mouse-wheel direction (+1 up, -1 down) from <MouseWheel> (Windows, macOS) or Button-4/5 (Linux)."""
    if getattr(e, 'num', None) == 4: return 1
    if getattr(e, 'num', None) == 5: return -1
    return 1 if e.delta > 0 else -1


def bind_wheel(widget, fn, all_=False):
    """Bind fn(event, direction) to the mouse wheel on every platform."""
    b = widget.bind_all if all_ else widget.bind
    for seq in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
        b(seq, lambda e: fn(e, wheel_delta(e)))


def unbind_wheel(widget):
    for seq in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
        widget.unbind_all(seq)


def open_folder(d):
    if WINDOWS: os.startfile(d)
    else: subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', d])


def show_in_explorer(path):
    if WINDOWS: subprocess.Popen(['explorer', '/select,', os.path.normpath(path)])
    else: open_folder(os.path.dirname(path))


def key_of(pairs, label, default=None):
    return next((k for l, k in pairs if l == label), default)


def label_of(pairs, key):
    return next((l for l, k in pairs if k == key), pairs[0][0])


def num_or_none(s, parse=float):
    s = str(s).strip()
    if not s: return None
    try:
        return parse(s)
    except (ValueError, ZeroDivisionError):
        return None


def fmt_size(n):
    return f'{n / 2 ** 20:.1f} MB' if n >= 2 ** 20 else f'{n / 1024:.0f} KB'


# ───────────────────────────────────────────── thumbnails for the grids
class ThumbLoader:
    """Decodes grid thumbnails on reader threads, newest request first; results go to the UI queue."""
    def __init__(self, cat, out_q, workers=3):
        self.cat, self.q = cat, out_q
        self.todo = OrderedDict()
        self.cv = threading.Condition()
        for _ in range(workers):
            threading.Thread(target=self._run, daemon=True).start()

    def request(self, key, job):
        with self.cv:
            if key in self.todo: self.todo.move_to_end(key)
            else: self.todo[key] = job
            while len(self.todo) > 600: self.todo.popitem(last=False)
            self.cv.notify()

    def forget(self, prefix, keep):
        """Drop queued requests of one grid that are no longer on screen."""
        with self.cv:
            for k in [k for k in self.todo if k[0] == prefix and k not in keep]:
                del self.todo[k]

    def _run(self):
        while True:
            with self.cv:
                while not self.todo: self.cv.wait()
                key, job = self.todo.popitem(last=True)
            try:
                im = self._load(job)
            except Exception:
                im = None
            self.q.put(('thumb_img', key, im))

    def _load(self, job):
        if job[0] == 'video':
            _, vid, w, h = job
            p = self.cat.best_video_thumb(vid, max(w, h))
            if not p: return None
            im = Image.open(p).convert('RGB')
            im.thumbnail((w, h), Image.LANCZOS)
            return im
        if job[0] == 'photo':
            _, pid, w, h = job
            p = self.cat.best_thumb(pid, max(w, h))
            if not p: return None
            im = Image.open(p)
            im.draft('RGB', (w, h))
            im = im.convert('RGB')
            s = min(w / im.width, h / im.height)
            if abs(s - 1) > 0.01:
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS if s < 1 else Image.BICUBIC)
            return im
        _, pid, box, size = job   # a face: square crop around the box, from the 1024 px thumbnail
        p = self.cat.best_thumb(pid, 1024)
        if not p: return None
        im = Image.open(p).convert('RGB')
        W, H = im.size
        x0, y0, x1, y1 = box
        cx, cy, half = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H, max((x1 - x0) * W, (y1 - y0) * H) * 0.7
        return im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((size, size), Image.LANCZOS)


# ───────────────────────────────────────────── the photo grid
class PhotoGrid:
    """A canvas that draws only the visible cells of a list of photo ids: from many small thumbnails up to one
    photo filling the view. Click selects, Ctrl+click toggles, Shift+click selects a range, dragging draws a
    selection box; arrows move, 0–5 rate, Enter / double-click shows one photo, Ctrl+wheel resizes."""
    GAP = 6
    PREFIX = 'p'

    def __init__(self, app, parent):
        self.app = app
        self.cv = tk.Canvas(parent, bg=C['bg'], highlightthickness=0, takefocus=1)
        self.sb = ttk.Scrollbar(parent, orient='vertical', command=self._yview)
        self.cv.pack(side='left', fill='both', expand=True)
        self.sb.pack(side='left', fill='y')
        self.ids, self.rows, self.pos = [], {}, {}
        self.sel, self.anchor, self.focus = set(), None, None
        self.zoom, self.prev_zoom, self.top = 4, 4, 0
        self.cache = OrderedDict()
        self.failed = set()
        self.empty_text = ''
        self._redraw_due = False
        self._press = self._band = None
        self.f_small, self.f_star, self.f_badge = (UI_FONT, 8), (UI_FONT, 11), (UI_FONT, 7, 'bold')
        from tkinter import font as tkfont
        self.star_w = tkfont.Font(font=self.f_star).measure('★') + 1
        self.char_w = tkfont.Font(font=self.f_small).measure('_DSC4471.NEF') / 12   # a typical file name's average
        cv = self.cv
        cv.bind('<Configure>', lambda e: self.request_redraw())
        cv.bind('<ButtonPress-1>', self._on_press)
        cv.bind('<B1-Motion>', self._on_motion)
        cv.bind('<ButtonRelease-1>', self._on_release)
        cv.bind('<Double-Button-1>', self._on_double)
        cv.bind('<Button-3>', self._on_menu)
        cv.bind('<Key>', self._on_key)
        cv.bind('<Control-a>', lambda e: self.select_all() or 'break')
        bind_wheel(cv, self._on_wheel)

    # ─── data
    def set_items(self, ids, rows, keep=True):
        self.ids, self.rows = ids, rows
        self.pos = {p: i for i, p in enumerate(ids)}
        if keep:
            self.sel &= set(self.pos)
        else:
            self.sel, self.top = set(), 0
        fpid = getattr(self, '_focus_pid', None)
        self.focus = self.pos.get(fpid) if fpid is not None else None
        self.anchor = self.focus
        self.request_redraw()
        self._changed()

    def selected_ids(self):
        if len(self.sel) == 1: return list(self.sel)
        return [p for p in self.ids if p in self.sel]

    def select_ids(self, pids):
        self.sel = {p for p in pids if p in self.pos}
        if self.sel:
            i = min(self.pos[p] for p in self.sel)
            self._set_focus(i); self.anchor = i
            self.ensure_visible(i)
        self._changed(); self.request_redraw()

    def select_all(self):
        self.sel = set(self.ids)
        self._changed(); self.request_redraw()

    def invalidate(self, pids):
        pids = set(pids)
        for k in [k for k in self.cache if k[1] in pids]: del self.cache[k]
        self.failed = {k for k in self.failed if k[1] not in pids}
        self.request_redraw()

    def _set_focus(self, i):
        self.focus = i
        self._focus_pid = self.ids[i] if i is not None and 0 <= i < len(self.ids) else None

    def _changed(self):
        self.app.selection_changed()

    # ─── geometry
    def geom(self):
        W, H = max(60, self.cv.winfo_width()), max(60, self.cv.winfo_height())
        g = self.GAP
        z = ZOOMS[self.zoom]
        if z == 0:
            band = int(26 * self.app.ui_scale)
            return W, H, g, 1, W - 2 * g, H - 2 * g, band
        cols = max(1, (W - g) // (z + g))
        cw = (W - g) // cols - g
        band = int(22 * self.app.ui_scale) if cw >= 110 else 0
        return W, H, g, cols, cw, cw + band, band

    def single(self):
        return ZOOMS[self.zoom] == 0

    def _content(self, H, g, cols, ch):
        rows = -(-len(self.ids) // cols)
        return g + rows * (ch + g)

    def ensure_visible(self, i):
        W, H, g, cols, cw, ch, band = self.geom()
        y = g + (i // cols) * (ch + g)
        if self.single() or y < self.top: self.top = y - g
        elif y + ch > self.top + H: self.top = y + ch + g - H
        self.request_redraw()

    def hit(self, x, y):
        """Canvas point -> (index or None, part) where part is ('star', n) on a cell's rating stars."""
        W, H, g, cols, cw, ch, band = self.geom()
        yy = y + self.top - g
        c, r = int((x - g) // (cw + g)), int(yy // (ch + g))
        if yy < 0 or c < 0 or c >= cols: return None, None
        lx, ly = x - g - c * (cw + g), yy - r * (ch + g)
        i = r * cols + c
        if lx > cw or ly > ch or i >= len(self.ids): return None, None
        if band and ly > ch - band and 4 <= lx < 8 + 5 * self.star_w:
            return i, ('star', min(5, max(1, int((lx - 8) // self.star_w) + 1)))
        return i, None

    def in_rect(self, x0, y0, x1, y1):
        """Ids of cells meeting a rectangle in content coordinates."""
        W, H, g, cols, cw, ch, band = self.geom()
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        c0, c1 = max(0, int((x0 - g) // (cw + g))), min(cols - 1, int((x1 - g) // (cw + g)))
        r0, r1 = max(0, int((y0 - g) // (ch + g))), int((y1 - g) // (ch + g))
        out = set()
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                i = r * cols + c
                if i < len(self.ids): out.add(self.ids[i])
        return out

    # ─── drawing
    def request_redraw(self):
        if not self._redraw_due:
            self._redraw_due = True
            self.cv.after(10, self.redraw)

    def redraw(self):
        self._redraw_due = False
        cv = self.cv
        cv.delete('all')
        W, H, g, cols, cw, ch, band = self.geom()
        n = len(self.ids)
        content = self._content(H, g, cols, ch)
        self.top = max(0, min(self.top, content - H))
        if not n:
            cv.create_text(W / 2, H / 2, text=self.empty_text, fill=C['muted'], justify='center', font=(UI_FONT, 11))
            self.sb.set(0, 1)
            return
        pitch = ch + g
        want = set()
        for r in range(self.top // pitch, min(-(-n // cols), (self.top + H) // pitch + 1)):
            for c in range(cols):
                i = r * cols + c
                if i >= n: break
                key = self.draw_cell(i, g + c * (cw + g), g + r * pitch - self.top, cw, ch, band)
                if key: want.add(key)
        self.app.loader.forget(self.PREFIX, want)
        while len(self.cache) > 900: self.cache.popitem(last=False)
        if self._band:
            x0, y0, x1, y1 = self._band
            cv.create_rectangle(x0, y0 - self.top, x1, y1 - self.top, outline=C['accent'], dash=(4, 3), width=1)
        self.sb.set(self.top / content, min(1, (self.top + H) / content))

    def cell_job(self, pid, bw, bh):
        row = self.rows.get(pid)
        if not row or row['thumb'] != 1: return None, None
        return (self.PREFIX, pid, bw, bh), ('photo', pid, bw, bh)

    def draw_cell(self, i, x, y, cw, ch, band):
        cv = self.cv
        pid = self.ids[i]
        row = self.rows.get(pid) or {}
        sel = pid in self.sel
        cv.create_rectangle(x, y, x + cw, y + ch, fill=C['card2'] if sel else C['card'], outline=C['accent'] if sel else C['card'], width=2)
        ih = ch - band
        bw, bh = max(8, cw - 8), max(8, ih - 8)
        key, job = self.cell_job(pid, bw, bh)
        ph = self.cache.get(key) if key else None
        if ph is not None:
            self.cache.move_to_end(key)
            cv.create_image(x + cw / 2, y + ih / 2, image=ph)
            if row.get('focus') and self.app.show_focus.get() and max(ph.width(), ph.height()) > FOCUS_MIN:
                self.draw_focus(FP.loads(row['focus']), x + (cw - ph.width()) / 2, y + (ih - ph.height()) / 2, ph.width(), ph.height())
        else:
            st = row.get('thumb', 0)
            msg = 'no preview' if st == -1 or key in self.failed else '' if key else 'making thumbnail…' if st == 0 else ''
            if key and key not in self.failed: self.app.loader.request(key, job)
            if cw >= 90:
                cv.create_text(x + cw / 2, y + ih / 2, text=(msg + '\n' if msg else '') + str(row.get('name', '')), fill=C['muted'],
                               font=self.f_small, width=cw - 12, justify='center')
        if cw >= 100:
            bx = x + 6
            if row.get('is_raw'):
                cv.create_rectangle(bx, y + 6, bx + 30, y + 19, fill='#000', outline='', stipple='gray50')
                cv.create_text(bx + 15, y + 12, text='RAW', fill=C['info'], font=self.f_badge); bx += 34
            if row.get('missing'):
                cv.create_text(bx, y + 12, anchor='w', text='⚠ missing', fill=C['warn'], font=self.f_badge)
        if band:
            yb = y + ih + band / 2 - 1
            r = row.get('rating') or 0
            for k in range(5):
                cv.create_text(x + 8 + k * self.star_w, yb, anchor='w', text='★', font=self.f_star, fill=C['warn'] if k < r else C['star_off'])
            room = cw - 20 - 5 * self.star_w
            if room > 6 * self.char_w:
                name = str(row.get('name', ''))
                if self.single() and row.get('taken'): name = f'{name}   ·   {row["taken"]}   ·   {i + 1} of {len(self.ids)}'
                fit = int(room / self.char_w)
                cv.create_text(x + cw - 6, yb, anchor='e', text=name if len(name) <= fit else '…' + name[-fit + 1:], fill=C['muted'], font=self.f_small)
        if i == self.focus and self.cv.focus_get() == self.cv:
            cv.create_rectangle(x + 3, y + 3, x + cw - 3, y + ch - 3, outline=C['muted'], dash=(2, 3))
        return key

    def draw_focus(self, boxes, x0, y0, w, h):
        """The camera's focus point(s), AF points and faces it found, over a photo drawn at x0, y0 and w × h."""
        for bx, by, bw, bh, kind in boxes:
            colour, width = FOCUS_STYLE.get(kind, FOCUS_STYLE['af'])
            hw, hh = max(5, bw * w / 2), max(5, bh * h / 2)
            cx, cy = x0 + bx * w, y0 + by * h
            if kind == 'focus':   # a dark outline under the red keeps it visible on bright and red subjects
                self.cv.create_rectangle(cx - hw - 1, cy - hh - 1, cx + hw + 1, cy + hh + 1, outline='#000', width=width + 2)
            self.cv.create_rectangle(cx - hw, cy - hh, cx + hw, cy + hh, outline=colour, width=width)

    def got(self, key, im):
        if im is None:
            self.failed.add(key)
        else:
            self.cache[key] = ImageTk.PhotoImage(im)
        self.request_redraw()

    # ─── scrolling and zoom
    def _yview(self, *a):
        W, H, g, cols, cw, ch, band = self.geom()
        content = self._content(H, g, cols, ch)
        if a[0] == 'moveto':
            self.top = int(float(a[1]) * content)
        elif a[0] == 'scroll':
            step = H - g if a[2] == 'pages' or self.single() else max(40, (ch + g) // 2)
            self.top += int(a[1]) * step
        self.request_redraw()

    def set_zoom(self, z, around=None):
        z = max(0, min(len(ZOOMS) - 1, z))
        if z == self.zoom: return
        i = around if around is not None else self.focus if self.focus is not None else self._first_visible()
        self.zoom = z
        self._zoomed(z)
        if i is not None: self.ensure_visible(i)
        self.request_redraw()

    def _first_visible(self):
        if not self.ids: return None
        W, H, g, cols, cw, ch, band = self.geom()
        return min(len(self.ids) - 1, (self.top // (ch + g)) * cols)

    def toggle_single(self, i=None):
        i = self.focus if i is None else i
        if self.single():
            self.set_zoom(self.prev_zoom if ZOOMS[self.prev_zoom] else 4, around=i)
        elif i is not None:
            self.prev_zoom = self.zoom
            self.sel = {self.ids[i]}; self._set_focus(i); self.anchor = i
            self._changed()
            self.set_zoom(len(ZOOMS) - 1, around=i)

    def _on_wheel(self, e, d):
        if e.state & CTRL:
            i, _ = self.hit(e.x, e.y)
            self.set_zoom(self.zoom + (1 if d > 0 else -1), around=i)
        elif self.single():
            self.move(-d)
        else:
            W, H, g, cols, cw, ch, band = self.geom()
            self.top -= d * max(60, (ch + g) // 2)
            self.request_redraw()

    # ─── mouse
    def _on_press(self, e):
        self.cv.focus_set()
        i, part = self.hit(e.x, e.y)
        if part and part[0] == 'star':
            pid = self.ids[i]
            cur = (self.rows.get(pid) or {}).get('rating', 0)
            targets = self.selected_ids() if pid in self.sel and len(self.sel) > 1 else [pid]
            self.rate(targets, 0 if cur == part[1] else part[1])
            self._press = None
            return
        self._press = (e.x, e.y + self.top, i, e.state, set(self.sel))
        self._band = None

    def _on_motion(self, e):
        if not self._press or self.single(): return
        x0, y0, i, state, base = self._press
        if self._band is None and abs(e.x - x0) + abs(e.y + self.top - y0) < 6: return
        H = self.cv.winfo_height()
        if e.y > H - 10: self.top += 25
        elif e.y < 10: self.top = max(0, self.top - 25)
        self._band = (x0, y0, e.x, e.y + self.top)
        hits = self.in_rect(*self._band)
        self.sel = (base | hits) if state & CTRL else hits
        self._changed()
        self.request_redraw()

    def _on_release(self, e):
        if not self._press: return
        x0, y0, i, state, base = self._press
        self._press = None
        if self._band is not None:
            self._band = None
            self.request_redraw()
            return
        self.click(i, state)

    def click(self, i, state=0):
        if i is None:
            if not state & CTRL: self.sel = set()
        elif state & SHIFT and self.anchor is not None:
            a, b = sorted((self.anchor, i))
            rng = set(self.ids[a:b + 1])
            self.sel = (self.sel | rng) if state & CTRL else rng
            self._set_focus(i)
        elif state & CTRL:
            self.sel ^= {self.ids[i]}
            self._set_focus(i); self.anchor = i
        else:
            self.sel = {self.ids[i]}
            self._set_focus(i); self.anchor = i
        if i is not None and self.single(): self.ensure_visible(i)
        self._changed()
        self.request_redraw()

    def _on_double(self, e):
        i, part = self.hit(e.x, e.y)
        if i is not None and not part: self.toggle_single(i)

    def _on_menu(self, e):
        i, _ = self.hit(e.x, e.y)
        if i is not None and self.ids[i] not in self.sel: self.click(i)
        self.app.grid_menu(e)

    # ─── keys
    def move(self, step, extend=False):
        n = len(self.ids)
        if not n: return
        i = self.focus if self.focus is not None else -1 if step > 0 else n
        j = max(0, min(n - 1, i + step))
        if extend and self.anchor is not None:
            a, b = sorted((self.anchor, j))
            self.sel = set(self.ids[a:b + 1])
        else:
            self.sel = {self.ids[j]}; self.anchor = j
        self._set_focus(j)
        self.ensure_visible(j)
        self._changed()

    def _on_key(self, e):
        k = e.keysym
        W, H, g, cols, cw, ch, band = self.geom()
        page = cols * max(1, H // (ch + g))
        steps = {'Left': -1, 'Right': 1, 'Up': -1 if self.single() else -cols, 'Down': 1 if self.single() else cols,
                 'Prior': -1 if self.single() else -page, 'Next': 1 if self.single() else page, 'Home': -10 ** 9, 'End': 10 ** 9}
        if k in steps:
            self.move(steps[k], bool(e.state & SHIFT))
            return 'break'
        if e.char and e.char in '012345' and not e.state & CTRL and self.PREFIX != 'f':
            ids = self.selected_ids()
            if ids: self.rate(ids, int(e.char))
            return 'break'
        if k in ('Return', 'space', 'KP_Enter'):
            self.toggle_single(); return 'break'
        if k == 'Delete' and self.PREFIX != 'f':
            self.on_delete(); return 'break'
        if k == 'Escape':
            if self.single(): self.toggle_single()
            else:
                self.sel = set(); self._changed(); self.request_redraw()
            return 'break'
        if e.char in ('+', '='): self.set_zoom(self.zoom + 1); return 'break'
        if e.char in ('-', '_'): self.set_zoom(self.zoom - 1); return 'break'


    # ─── what the app does for this grid
    def rate(self, ids, n):
        self.app.set_rating(ids, n)

    def on_delete(self):
        self.app.forget_deleted()

    def _zoomed(self, z):
        self.app.zoom_changed(z)


class FaceGrid(PhotoGrid):
    """The same grid for face crops (ids are face ids): one fixed size, no stars."""
    PREFIX = 'f'

    def geom(self):
        W, H = max(60, self.cv.winfo_width()), max(60, self.cv.winfo_height())
        g, z = self.GAP, int(112 * self.app.ui_scale)
        cols = max(1, (W - g) // (z + g))
        cw = (W - g) // cols - g
        return W, H, g, cols, cw, cw, 0

    def single(self):
        return False

    def cell_job(self, fid, bw, bh):
        r = self.rows.get(fid)
        if not r: return None, None
        s = min(bw, bh)
        return (self.PREFIX, fid, s), ('face', r['photo_id'], (r['x0'], r['y0'], r['x1'], r['y1']), s)

    def draw_cell(self, i, x, y, cw, ch, band):
        key = super().draw_cell(i, x, y, cw, ch, band)
        r = self.rows.get(self.ids[i]) or {}
        if r.get('assigned') == 'auto':   # suggested, not yet confirmed
            self.cv.create_oval(x + cw - 22, y + 6, x + cw - 6, y + 22, fill=C['warn'], outline='')
            self.cv.create_text(x + cw - 14, y + 14, text='?', fill='#000', font=self.f_badge)
        if 'person' in r:   # the faces of one photo: who each one is
            self.cv.create_rectangle(x + 2, y + ch - 20, x + cw - 2, y + ch - 2, fill='#000', outline='', stipple='gray50')
            self.cv.create_text(x + cw / 2, y + ch - 11, text=r['person'] or 'unnamed', width=cw - 8, font=self.f_small,
                                fill=C['text'] if r['person'] else C['muted'])
        return key

    def set_zoom(self, z, around=None):
        pass

    def _changed(self):
        self.app.face_selection_changed()

    def toggle_single(self, i=None):
        i = self.focus if i is None else i
        if i is not None: self.app.show_face_photo(self.ids[i])

    def _on_menu(self, e):
        pass


class VideoGrid(PhotoGrid):
    """The same grid for videos (ids are video ids): a frame of each with its length; double-click or Enter plays it."""
    PREFIX = 'v'

    def single(self):
        return False

    def set_zoom(self, z, around=None):
        super().set_zoom(min(z, len(ZOOMS) - 2), around)   # no one-filling-the-view size: a video plays in its own player

    def cell_job(self, vid, bw, bh):
        row = self.rows.get(vid)
        if not row or row['thumb'] != 1: return None, None
        return (self.PREFIX, vid, bw, bh), ('video', vid, bw, bh)

    def draw_cell(self, i, x, y, cw, ch, band):
        key = super().draw_cell(i, x, y, cw, ch, band)
        r = self.rows.get(self.ids[i]) or {}
        if cw >= 90:
            d = L.fmt_duration(r.get('duration'))
            t = self.cv.create_text(x + cw - 9, y + ch - band - 12, anchor='e', text='▶ ' + d if d else '▶', fill='#fff', font=self.f_badge)
            x0, y0, x1, y1 = self.cv.bbox(t)
            self.cv.create_rectangle(x0 - 4, y0 - 2, x1 + 4, y1 + 2, fill='#000', outline='', stipple='gray50')
            self.cv.tag_raise(t)
        return key

    def rate(self, ids, n):
        self.app.set_video_rating(ids, n)

    def on_delete(self):
        self.app.forget_deleted_videos()

    def _zoomed(self, z):
        self.app.video_zoom_changed(z)

    def _changed(self):
        self.app.video_selection_changed()

    def toggle_single(self, i=None):
        i = self.focus if i is None else i
        if i is not None: self.app.play_videos([self.ids[i]])

    def _on_menu(self, e):
        i, _ = self.hit(e.x, e.y)
        if i is not None and self.ids[i] not in self.sel: self.click(i)
        self.app.video_menu(e)


# ───────────────────────────────────────────── the app
class App:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.job = None
        self.busy = False
        self.settings = self._load_settings()
        s = self.settings
        self.cat = L.Catalog(s.get('library_dir') or L.DEFAULT_LIBRARY)
        self.cat.set_thumb_format(s.get('thumb_format', 'avif'), s.get('thumb_quality'))
        self.ai = None
        self.loader = ThumbLoader(self.cat, self.q)
        self.scope = None                 # what the Browse trees point at
        self.results = None               # (label, [(id, score)]) from a search by meaning / similar photos
        self._tree_spec = object()
        self._filter_due = self._sel_due = None
        self._loading_filter = self._quiet_tree = self._desc_mixed = False
        self._sel_rows, self._tag_names, self._tag_people, self.vfilters = {}, [], set(), []
        self.cat.sync_person_tags()   # names given before person tags existed, or by another copy of the app
        self.devices = [('cpu', 'CPU')]
        self.persons = {}
        self.kind_filter = list(KIND_FILTER)

        self.ui_scale = max(1.0, root.winfo_fpixels('1i') / 96)
        root.title('Photo Library desktop')
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(s.get('geometry') or f'{int(sw * 0.85)}x{int(sh * 0.82)}+{int(sw * 0.07)}+{int(sh * 0.05)}')
        root.minsize(int(1100 * self.ui_scale), int(640 * self.ui_scale))
        if s.get('zoomed'):
            try:
                root.state('zoomed') if WINDOWS else root.attributes('-zoomed', True)
            except tk.TclError:
                pass
        root.configure(bg=C['bg'])
        self._style()
        self._build()
        root.protocol('WM_DELETE_WINDOW', self.on_close)
        root.after(50, self._poll)
        root.after(80, self.refresh_all)
        threading.Thread(target=self._probe, daemon=True).start()
        self._clean_send_lists()

    # ─────────────────────────────── settings
    def _load_settings(self):
        try:
            with open(SETTINGS_PATH, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_settings(self):
        s = self.settings
        zoomed = self.root.state() == 'zoomed'
        s.update(zoomed=zoomed, zoom=self.grid.zoom, sort=self.sort.get(), desc=self.desc.get(), recursive=self.recursive.get(),
                 browse_tab=self.browse.index('current'), library_dir=self.lib_dir.get().strip() or L.DEFAULT_LIBRARY,
                 rawdemosaic_dir=self.rd_dir.get().strip(), panostitch_dir=self.ps_dir.get().strip(), batch_settings=self.batch_json.get().strip(),
                 thumb_mode=key_of(THUMB_MODES, self.thumb_mode.get(), 1024), models_dir=self.models_dir.get().strip(),
                 device=self.device_key(), ai_faces=self.ai_faces.get(), ai_embed=self.ai_embed.get(), ai_caption=self.ai_caption.get(),
                 ai_auto=self.ai_auto.get(), show_focus=self.show_focus.get(), thumb_format=self.cat.thumb_fmt, thumb_quality=self.cat.thumb_q,
                 video_zoom=self.vgrid.zoom, video_sort=self.v_sort.get(), video_desc=self.v_desc.get(), video_recursive=self.v_recursive.get())
        if not zoomed: s['geometry'] = self.root.geometry()
        try:
            with open(SETTINGS_PATH, 'w', encoding='utf-8') as f:
                json.dump(s, f, indent=1)
        except Exception:
            pass

    def min_preview(self):
        return key_of(THUMB_MODES, self.thumb_mode.get(), 1024)

    def _thumb_format_changed(self, new_format=False):
        fmt = key_of(THUMB_FORMAT_LABELS, self.thumb_fmt_lbl.get(), 'avif')
        if new_format: self.thumb_q.set(str(L.THUMB_QUALITY[fmt]))   # each format's own sensible default
        try:
            q = int(float(self.thumb_q.get()))
        except ValueError:
            q = L.THUMB_QUALITY[fmt]
        self.cat.set_thumb_format(fmt, q)
        self.thumb_q.set(str(self.cat.thumb_q))

    def estimate_thumbs(self):
        self._thumb_format_changed()
        fmt, q = self.cat.thumb_fmt, self.cat.thumb_q

        def done(r):
            if not r: return
            name = f'{label_of(THUMB_FORMAT_LABELS, fmt).split(" —")[0]} {q}'
            txt = (f'Thumbnails now: {L.fmt_bytes(r["bytes"])} in {r["files"]:,} files. As {name}: about {L.fmt_bytes(r["estimate"])} '
                   f'({(r["ratio"] - 1) * 100:+.0f}%,\nfrom {r["sample"]} photos tried). {r["todo"]:,} photos\' thumbnails are not {name} yet.')
            self.thumb_est_lbl.configure(text=txt)
            self.log('info', txt.replace('\n', ' '))
        self.run_task('Estimating', lambda job: self.cat.estimate_thumbs(fmt, q), done=done)

    def recompress_thumbs(self):
        self._thumb_format_changed()
        spec = self.cat.thumb_spec()
        n = self.cat.q1("SELECT COUNT(*) FROM photos WHERE thumb = 1 AND COALESCE(thumb_spec, 'jpeg88') != ?", (spec,))[0]
        name = f'{label_of(THUMB_FORMAT_LABELS, self.cat.thumb_fmt).split(" —")[0]} {self.cat.thumb_q}'
        if not n:
            messagebox.showinfo(APP, f'Every thumbnail is already {name}.'); return
        if not messagebox.askyesno(APP, f'Re-encode the thumbnails of {n:,} photos as {name}?\n\n'
                                        'They are made from the thumbnails already stored, so the photos themselves aren\'t needed and '
                                        'it is quick — but it is a second encoding, with a slight extra loss. (Right-click photos → '
                                        'Rebuild thumbnails makes them afresh from the originals instead.)\n\n'
                                        'Cancel stops it at any point; running it again carries on where it stopped.'): return
        self.run_task('Recompressing thumbnails', lambda job: self.cat.recompress_thumbs(job),
                      done=lambda r: (self.refresh_settings_info(), self.thumb_est_lbl.configure(
                          text=f'{r[0]:,} photos recompressed: {L.fmt_bytes(r[1])} → {L.fmt_bytes(r[2])}.') if r and r[0] else None))

    def rebuild_thumbs_dialog(self):
        self._thumb_format_changed()
        self.run_task('Counting thumbnails', lambda job: self.cat.rebuild_counts(), done=self._rebuild_dialog)

    def _rebuild_dialog(self, n):
        name = f'{label_of(THUMB_FORMAT_LABELS, self.cat.thumb_fmt).split(" —")[0]} {self.cat.thumb_q}'
        if not n['all']:
            messagebox.showinfo(APP, 'No catalogued photo is on disk.'); return
        w = tk.Toplevel(self.root, bg=C['card'], padx=14, pady=12)
        w.title('Rebuild thumbnails'); w.transient(self.root)
        ttk.Label(w, text='Rebuild thumbnails from the originals', style='Big.TLabel').pack(anchor='w')
        ttk.Label(w, text=f'Thumbnails are made afresh from each photo, as {name}. Only the thumbnails are redone: ratings, tags, '
                          'descriptions, faces and the rest are untouched, and each photo keeps its old thumbnails until its new '
                          'ones are written. Photos that are missing keep theirs.',
                  style='Muted.TLabel', wraplength=int(440 * self.ui_scale), justify='left').pack(anchor='w', pady=(4, 8))
        ph = lambda k: f'{k:,} photo' + ('' if k == 1 else 's')
        parts = f'; {n["parts"]:,} unfinished file{"" if n["parts"] == 1 else "s"} cleared away' if n['parts'] else ''
        choices = [('missing', f'Missing ones: {ph(n["missing"])} (never made, failed, or not all on disk{parts})'),
                   ('format', f'Not {name} yet: {ph(n["format"])} (the missing ones too)')]
        if n['left']:
            choices += [('carry', f'All, carrying on the rebuild that was stopped: {ph(n["left"])} still to do'),
                        ('all', f'All, starting again: {ph(n["all"])}')]
        else:
            choices += [('all', f'All: {ph(n["all"])}')]
        pick = tk.StringVar(value='missing' if n['missing'] or not n['format'] else 'format')
        for k, text in choices:
            ttk.Radiobutton(w, text=text, value=k, variable=pick, style='Card.TRadiobutton').pack(anchor='w', pady=1)
        ttk.Label(w, text='Each photo\'s original is read (RAW files may be demosaiced), so this is much slower than Recompress. '
                          'Cancel stops it at any point; doing it again carries on where it stopped.',
                  style='Muted.TLabel', wraplength=int(440 * self.ui_scale), justify='left').pack(anchor='w', pady=(8, 0))

        def go():
            k = pick.get()
            which, restart = ('all', False) if k == 'carry' else (k, True)
            count = n['left'] if k == 'carry' else n[k]
            w.destroy()
            if not count and not n['parts']:
                messagebox.showinfo(APP, 'There is nothing to rebuild.'); return
            min_prev, rd = self.min_preview(), self.rd_dir.get().strip()
            self.run_task('Rebuilding thumbnails', lambda job: self.cat.rebuild_thumbs(which, job, min_prev, rd, restart),
                          done=lambda r: self.refresh_settings_info())
        self._button_row(w, [('Rebuild', go), ('Cancel', w.destroy)], pady=(10, 0))
        w.grab_set()

    # ─────────────────────────────── look
    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use('clam')
        f = (UI_FONT, 10)
        self.root.option_add('*Font', f)
        st.configure('.', background=C['bg'], foreground=C['text'], fieldbackground=C['input'], bordercolor=C['border'],
                     lightcolor=C['border'], darkcolor=C['border'], troughcolor=C['track'], font=f,
                     selectbackground=C['accent'], selectforeground='#000', insertcolor=C['text'])
        st.configure('Card.TFrame', background=C['card'])
        st.configure('Card.TLabel', background=C['card'], foreground=C['text'])
        st.configure('Muted.TLabel', background=C['card'], foreground=C['muted'], font=(UI_FONT, 9))
        st.configure('Head.TLabel', background=C['card'], foreground=C['accent'], font=(UI_FONT, 11, 'bold'))
        st.configure('Big.TLabel', background=C['card'], foreground=C['text'], font=(UI_FONT, 11, 'bold'))
        st.configure('Info.TLabel', background=C['card'], foreground=C['info'], font=(UI_FONT, 9, 'bold'))
        st.configure('Title.TLabel', background=C['bg'], foreground=C['text'], font=(UI_FONT, 16, 'bold'))
        st.configure('Sub.TLabel', background=C['bg'], foreground=C['muted'])
        st.configure('Status.TLabel', background=C['bg'], foreground=C['muted'], font=(UI_FONT, 9))
        st.configure('Card.TCheckbutton', background=C['card'], foreground=C['text'])
        st.map('Card.TCheckbutton', background=[('active', C['card'])], indicatorcolor=[('selected', C['accent']), ('!selected', C['input'])])
        st.configure('Card.TRadiobutton', background=C['card'], foreground=C['text'])
        st.map('Card.TRadiobutton', background=[('active', C['card'])], indicatorcolor=[('selected', C['accent']), ('!selected', C['input'])])
        st.configure('TButton', background=C['card2'], foreground=C['text'], padding=(10, 5), borderwidth=1)
        st.map('TButton', background=[('disabled', C['card']), ('active', C['border'])], foreground=[('disabled', C['muted'])])
        st.configure('Small.TButton', padding=(6, 2))
        st.configure('Accent.TButton', background=C['accent'], foreground='#111', font=(UI_FONT, 10, 'bold'), padding=(14, 7))
        st.map('Accent.TButton', background=[('disabled', C['card2']), ('active', C['accent_hover'])], foreground=[('disabled', C['muted'])])
        st.configure('TCombobox', fieldbackground=C['input'], background=C['card2'], foreground=C['text'], arrowcolor=C['text'])
        st.map('TCombobox', fieldbackground=[('readonly', C['input']), ('disabled', C['card'])], foreground=[('readonly', C['text']), ('disabled', C['muted'])],
               selectbackground=[('readonly', C['input'])], selectforeground=[('readonly', C['text'])])
        self.root.option_add('*TCombobox*Listbox.background', C['input'])
        self.root.option_add('*TCombobox*Listbox.foreground', C['text'])
        self.root.option_add('*TCombobox*Listbox.selectBackground', C['accent'])
        st.configure('TEntry', fieldbackground=C['input'], foreground=C['text'])
        st.configure('Horizontal.TProgressbar', background=C['accent'], troughcolor=C['track'], thickness=10)
        st.configure('TNotebook', background=C['bg'], borderwidth=0)
        st.configure('TNotebook.Tab', background=C['card'], foreground=C['muted'], padding=(16, 6))
        st.map('TNotebook.Tab', background=[('selected', C['card2'])], foreground=[('selected', C['accent'])])
        st.configure('Card.TNotebook', background=C['card'], borderwidth=0)
        st.configure('Card.TNotebook.Tab', background=C['input'], foreground=C['muted'], padding=(12, 4))
        st.map('Card.TNotebook.Tab', background=[('selected', C['card2'])], foreground=[('selected', C['accent'])])
        st.configure('Vertical.TScrollbar', background=C['card2'], troughcolor=C['card'], arrowcolor=C['muted'])
        st.configure('Horizontal.TScale', background=C['card'], troughcolor=C['track'])
        st.configure('Treeview', background=C['input'], fieldbackground=C['input'], foreground=C['text'], bordercolor=C['border'],
                     rowheight=int(22 * self.ui_scale))
        st.map('Treeview', background=[('selected', C['accent'])], foreground=[('selected', '#000')])

    def _card(self, parent, title=None, **pack):
        fr = ttk.Frame(parent, style='Card.TFrame', padding=10)
        fr.pack(**({'fill': 'x', 'pady': (0, 8)} | pack))
        if title:
            ttk.Label(fr, text=title, style='Head.TLabel').pack(anchor='w', pady=(0, 6))
        return fr

    def _listbox(self, parent, height):
        return tk.Listbox(parent, height=height, bg=C['input'], fg=C['text'], selectbackground=C['accent'],
                          selectforeground='#000', highlightthickness=1, highlightbackground=C['border'],
                          highlightcolor=C['accent'], relief='flat', activestyle='none', exportselection=False)

    def _scrolled_listbox(self, parent, height, **pack):
        lf = ttk.Frame(parent, style='Card.TFrame')
        lf.pack(**({'fill': 'x'} | pack))
        lb = self._listbox(lf, height)
        sb = ttk.Scrollbar(lf, orient='vertical', command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        lb.pack(side='left', fill='both', expand=True)
        sb.pack(side='left', fill='y')
        return lb

    def _tree(self, parent, height):
        lf = ttk.Frame(parent, style='Card.TFrame')
        lf.pack(fill='both', expand=True)
        t = ttk.Treeview(lf, columns=('n',), show='tree', height=height, selectmode='browse')
        t.column('#0', stretch=True, width=200)
        t.column('n', width=int(56 * self.ui_scale), anchor='e', stretch=False)
        t.tag_configure('empty', foreground=C['muted'])
        sb = ttk.Scrollbar(lf, orient='vertical', command=t.yview)
        t.configure(yscrollcommand=sb.set)
        t.pack(side='left', fill='both', expand=True)
        sb.pack(side='left', fill='y')
        return t

    def _row(self, parent, label, widget_factory, width=10):
        r = ttk.Frame(parent, style='Card.TFrame')
        r.pack(fill='x', pady=2)
        ttk.Label(r, text=label, style='Card.TLabel', width=width).pack(side='left')
        w = widget_factory(r)
        w.pack(side='left', fill='x', expand=True)
        return w

    def _range_row(self, parent, label, lo, hi, hint='', width=10):
        r = ttk.Frame(parent, style='Card.TFrame')
        r.pack(fill='x', pady=2)
        ttk.Label(r, text=label, style='Card.TLabel', width=width).pack(side='left')
        ttk.Entry(r, textvariable=lo, width=9).pack(side='left', fill='x', expand=True)
        ttk.Label(r, text=' – ', style='Muted.TLabel').pack(side='left')
        ttk.Entry(r, textvariable=hi, width=9).pack(side='left', fill='x', expand=True)
        if hint: ttk.Label(r, text=' ' + hint, style='Muted.TLabel', width=4).pack(side='left')

    def _combo(self, parent, var, pairs_or_values, width=None, editable=False):
        vals = [l for l, _ in pairs_or_values] if pairs_or_values and isinstance(pairs_or_values[0], tuple) else list(pairs_or_values)
        cb = ttk.Combobox(parent, textvariable=var, state='normal' if editable else 'readonly', values=vals)
        if width: cb.configure(width=width)
        return cb

    def _button_row(self, parent, buttons, pady=(6, 0)):
        br = ttk.Frame(parent, style='Card.TFrame')
        br.pack(fill='x', pady=pady)
        out = []
        for i, (text, cmd) in enumerate(buttons):
            b = ttk.Button(br, text=text, command=cmd, style='Small.TButton')
            b.pack(side='left', padx=(0 if i == 0 else 4, 0))
            out.append(b)
        return out

    def _scroll_column(self, tab, width=340, side='left'):
        """Fixed-width column that scrolls when it is taller than the window. Returns (inner, pinned)."""
        outer = ttk.Frame(tab, width=int(width * self.ui_scale))
        outer.pack(side=side, fill='y')
        outer.pack_propagate(False)
        pinned = ttk.Frame(outer)
        pinned.pack(side='bottom', fill='x')
        cv = tk.Canvas(outer, bg=C['bg'], highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient='vertical', command=cv.yview)
        inner = ttk.Frame(cv)
        win = cv.create_window(0, 0, window=inner, anchor='nw')
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side='left', fill='both', expand=True)

        def relayout(_=None):
            cv.configure(scrollregion=(0, 0, inner.winfo_reqwidth(), inner.winfo_reqheight()))
            need = inner.winfo_reqheight() > cv.winfo_height() + 1
            if need and not sb.winfo_ismapped():
                sb.pack(side='right', fill='y', before=cv)
            elif not need and sb.winfo_ismapped():
                sb.pack_forget(); cv.yview_moveto(0)
            cv.itemconfigure(win, width=cv.winfo_width())
        inner.bind('<Configure>', relayout)
        cv.bind('<Configure>', relayout)

        def wheel(e, d):
            if sb.winfo_ismapped() and not isinstance(e.widget, (ttk.Treeview, tk.Listbox, tk.Text)):
                cv.yview_scroll(-d, 'units')
        outer.bind('<Enter>', lambda e: bind_wheel(self.root, wheel, all_=True))
        outer.bind('<Leave>', lambda e: unbind_wheel(self.root))
        return inner, pinned

    # ─────────────────────────────── layout
    def _build(self):
        top = ttk.Frame(self.root, padding=(14, 10, 14, 4))
        top.pack(fill='x')
        ttk.Label(top, text='PHOTO LIBRARY', style='Title.TLabel').pack(side='left')
        ttk.Label(top, text='  desktop · your photos stay where they are: the catalog only reads them', style='Sub.TLabel').pack(side='left', pady=(5, 0))
        ttk.Button(top, text='Rescan all', command=self.rescan_all).pack(side='right')
        ttk.Button(top, text='Add folder…', style='Accent.TButton', command=self.add_folder).pack(side='right', padx=6)

        bottom = ttk.Frame(self.root, padding=(14, 0, 14, 10))
        bottom.pack(side='bottom', fill='x')
        pr = ttk.Frame(bottom)
        pr.pack(fill='x', pady=(0, 4))
        self.progress = ttk.Progressbar(pr, maximum=1000, style='Horizontal.TProgressbar')
        self.progress.pack(side='left', fill='x', expand=True)
        self.cancel_btn = ttk.Button(pr, text='Cancel', command=self.cancel, state='disabled')
        self.cancel_btn.pack(side='left', padx=(8, 0))
        self.status = ttk.Label(bottom, text='Ready.', style='Status.TLabel')
        self.status.pack(fill='x')
        lf = ttk.Frame(bottom)
        lf.pack(fill='x', pady=(4, 0))
        self.log_text = tk.Text(lf, height=4, bg=C['input'], fg=C['text'], relief='flat', wrap='word',
                                highlightthickness=1, highlightbackground=C['border'], font=(MONO_FONT, 9), state='disabled')
        sb = ttk.Scrollbar(lf, orient='vertical', command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side='left', fill='x', expand=True)
        sb.pack(side='left', fill='y')
        for tag in ('ok', 'err', 'info', 'warn'):
            self.log_text.tag_configure(tag, foreground=C[tag])
        self.log_text.tag_configure('time', foreground=C['muted'])

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill='both', expand=True, padx=14, pady=(4, 8))
        self._build_settings_vars()
        self._build_library_tab()
        self._build_videos_tab()
        self._build_people_tab()
        self._build_settings_tab()
        self.nb.bind('<<NotebookTabChanged>>', lambda e: self._tab_changed())

    def _build_settings_vars(self):
        s = self.settings
        self.lib_dir = tk.StringVar(value=s.get('library_dir') or L.DEFAULT_LIBRARY)
        self.rd_dir = tk.StringVar(value=s.get('rawdemosaic_dir') or L.DEFAULT_RAWDEMOSAIC)
        self.ps_dir = tk.StringVar(value=s.get('panostitch_dir') or DEFAULT_PANOSTITCH)
        self.batch_json = tk.StringVar(value=s.get('batch_settings', ''))
        self.thumb_mode = tk.StringVar(value=label_of(THUMB_MODES, s.get('thumb_mode', 1024)))
        self.thumb_fmt_lbl = tk.StringVar(value=label_of(THUMB_FORMAT_LABELS, self.cat.thumb_fmt))
        self.thumb_q = tk.StringVar(value=str(self.cat.thumb_q))
        self.models_dir = tk.StringVar(value=s.get('models_dir') or AI.DEFAULT_MODELS)
        self.device = tk.StringVar(value='')
        self.ai_faces = tk.BooleanVar(value=s.get('ai_faces', True))
        self.ai_embed = tk.BooleanVar(value=s.get('ai_embed', True))
        self.ai_caption = tk.BooleanVar(value=s.get('ai_caption', True))
        self.ai_auto = tk.BooleanVar(value=s.get('ai_auto', True))
        self.recursive = tk.BooleanVar(value=s.get('recursive', True))
        self.sort = tk.StringVar(value=s.get('sort', 'Date taken'))
        self.desc = tk.BooleanVar(value=s.get('desc', False))

    # ─── tab 1: library
    def _build_library_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, 8, 0, 0))
        self.nb.add(tab, text='  Library  ')
        left, _ = self._scroll_column(tab, 330)
        right, rpinned = self._scroll_column(tab, 330, side='right')
        mid = ttk.Frame(tab)
        mid.pack(side='left', fill='both', expand=True, padx=10)

        c = self._card(left, 'Browse')
        self.browse = ttk.Notebook(c, style='Card.TNotebook')
        self.browse.pack(fill='both', expand=True)
        f = ttk.Frame(self.browse, style='Card.TFrame', padding=(0, 6, 0, 0))
        self.browse.add(f, text='Folders')
        self.ftree = self._tree(f, 14)
        ttk.Checkbutton(f, text='Include subfolders', variable=self.recursive, style='Card.TCheckbutton',
                        command=self._scope_changed).pack(anchor='w', pady=(4, 0))
        f = ttk.Frame(self.browse, style='Card.TFrame', padding=(0, 6, 0, 0))
        self.browse.add(f, text='Dates')
        self.dtree = self._tree(f, 15)
        f = ttk.Frame(self.browse, style='Card.TFrame', padding=(0, 6, 0, 0))
        self.browse.add(f, text='Virtual folders')
        ttk.Label(f, text='Saved filters: each shows every photo in the library that matches it.',
                  style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left').pack(anchor='w', pady=(0, 4))
        self.vlist = self._scrolled_listbox(f, 12, fill='both', expand=True)
        self._button_row(f, [('Save filter as…', self.save_virtual), ('Update', self.update_virtual), ('Delete', self.delete_virtual)])
        self.ftree.bind('<<TreeviewSelect>>', lambda e: self._scope_changed())
        self.dtree.bind('<<TreeviewSelect>>', lambda e: self._scope_changed())
        self.vlist.bind('<<ListboxSelect>>', lambda e: self._virtual_selected())
        self.browse.bind('<<NotebookTabChanged>>', lambda e: self._scope_changed())
        self.ftree.bind('<Button-3>', self._folder_menu)

        c = self._card(left, 'Filter')
        self.f_rating, self.f_tags, self.f_tagmode = tk.StringVar(value='Any'), tk.StringVar(), tk.StringVar(value='all')
        self.f_camera, self.f_lens, self.f_person = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.f_gps, self.f_kind = tk.StringVar(value='Any'), tk.StringVar(value='Any')
        self.f_iso = (tk.StringVar(), tk.StringVar()); self.f_ap = (tk.StringVar(), tk.StringVar())
        self.f_focal = (tk.StringVar(), tk.StringVar()); self.f_exp = (tk.StringVar(), tk.StringVar())
        self.f_date = (tk.StringVar(), tk.StringVar())
        self._row(c, 'Rating', lambda p: self._combo(p, self.f_rating, RATING_FILTER))
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='Tags', style='Card.TLabel', width=10).pack(side='left')
        ttk.Entry(r, textvariable=self.f_tags).pack(side='left', fill='x', expand=True)
        self._combo(r, self.f_tagmode, ['all', 'any'], 4).pack(side='left', padx=(4, 0))
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='', style='Card.TLabel', width=10).pack(side='left')
        self.f_tagpick = tk.StringVar()
        self.f_tagpick_box = self._combo(r, self.f_tagpick, ['(add a tag)'])
        self.f_tagpick_box.pack(side='left', fill='x', expand=True)
        self.f_tagpick_box.bind('<<ComboboxSelected>>', lambda e: self._pick_filter_tag())
        self.f_camera_box = self._row(c, 'Camera', lambda p: self._combo(p, self.f_camera, ['']))
        self.f_lens_box = self._row(c, 'Lens', lambda p: self._combo(p, self.f_lens, ['']))
        self.f_person_box = self._row(c, 'Person', lambda p: self._combo(p, self.f_person, ['']))
        self._range_row(c, 'ISO', *self.f_iso)
        self._range_row(c, 'Aperture', *self.f_ap, hint='f/')
        self._range_row(c, 'Focal', *self.f_focal, hint='mm')
        self._range_row(c, 'Shutter', *self.f_exp, hint='s')
        self._range_row(c, 'Date', *self.f_date)
        self._row(c, 'Location', lambda p: self._combo(p, self.f_gps, GPS_FILTER))
        self.f_kind_box = self._row(c, 'File type', lambda p: self._combo(p, self.f_kind, KIND_FILTER))
        ttk.Label(c, text='Ranges: either end may be empty. Shutter as 1/250 or 2; dates as 2024-05-31 (or just 2024).',
                  style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left').pack(anchor='w', pady=(4, 0))
        self._button_row(c, [('Clear filter', self.clear_filter), ('Save as virtual folder…', self.save_virtual)])
        for v in (self.f_rating, self.f_tags, self.f_tagmode, self.f_camera, self.f_lens, self.f_person, self.f_gps, self.f_kind,
                  *self.f_iso, *self.f_ap, *self.f_focal, *self.f_exp, *self.f_date):
            v.trace_add('write', lambda *a: self._filter_changed())

        tb = ttk.Frame(mid, style='Card.TFrame', padding=(8, 6))
        tb.pack(fill='x', pady=(0, 8))
        bar = ttk.Frame(tb, style='Card.TFrame')
        bar.pack(fill='x')
        self.search_var = tk.StringVar()
        se = ttk.Entry(bar, textvariable=self.search_var, width=30)
        se.pack(side='left', fill='x', expand=True)
        se.bind('<Return>', lambda e: self.search())
        self.search_var.trace_add('write', lambda *a: self.search_mode.get() == SEARCH_MODES[0] and self._filter_changed())
        self.search_mode = tk.StringVar(value=SEARCH_MODES[0])
        self._combo(bar, self.search_mode, SEARCH_MODES, 13).pack(side='left', padx=4)
        ttk.Button(bar, text='Search', style='Small.TButton', command=self.search).pack(side='left')
        self.results_lbl = ttk.Label(bar, text='', style='Info.TLabel')
        self.results_lbl.pack(side='left', padx=(10, 0))
        self.results_clear = ttk.Button(bar, text='✕ Show all', style='Small.TButton', command=self.clear_results)
        bar = ttk.Frame(tb, style='Card.TFrame')
        bar.pack(fill='x', pady=(6, 0))
        self.zoom_var = tk.IntVar(value=int(self.settings.get('zoom', 4)))
        self.zoom_lbl = ttk.Label(bar, text='', style='Muted.TLabel', width=9)
        self.zoom_lbl.pack(side='right')
        ttk.Scale(bar, from_=0, to=len(ZOOMS) - 1, variable=self.zoom_var, orient='horizontal', length=int(150 * self.ui_scale),
                  command=lambda v: self.grid.set_zoom(round(float(v)))).pack(side='right', padx=(4, 4))
        ttk.Label(bar, text='Size', style='Card.TLabel').pack(side='right', padx=(12, 0))
        self.show_focus = tk.BooleanVar(value=self.settings.get('show_focus', False))
        ttk.Checkbutton(bar, text='Focus points', variable=self.show_focus, style='Card.TCheckbutton',
                        command=lambda: self.grid.request_redraw()).pack(side='right')
        ttk.Label(bar, text='Sort', style='Card.TLabel').pack(side='left')
        sc = self._combo(bar, self.sort, list(L.SORTS), 11)
        sc.pack(side='left', padx=4)
        sc.bind('<<ComboboxSelected>>', lambda e: self.refresh())
        ttk.Checkbutton(bar, text='Descending', variable=self.desc, style='Card.TCheckbutton', command=lambda: self.refresh()).pack(side='left')

        gc = ttk.Frame(mid, style='Card.TFrame', padding=4)
        gc.pack(fill='both', expand=True)
        self.grid = PhotoGrid(self, gc)
        self.grid.zoom = self.zoom_var.get()
        self.zoom_changed(self.grid.zoom)

        c = self._card(right, 'Selection')
        self.sel_title = ttk.Label(c, text='Nothing selected', style='Big.TLabel', wraplength=int(290 * self.ui_scale), justify='left')
        self.sel_title.pack(anchor='w')
        self.sel_info = ttk.Label(c, text='', style='Muted.TLabel', wraplength=int(300 * self.ui_scale), justify='left')
        self.sel_info.pack(anchor='w', pady=(4, 0))
        sr = ttk.Frame(c, style='Card.TFrame'); sr.pack(fill='x', pady=(8, 0))
        self.stars = []
        for k in range(1, 6):
            lb = tk.Label(sr, text='★', font=(UI_FONT, 18), bg=C['card'], fg=C['star_off'], cursor='hand2')
            lb.pack(side='left')
            lb.bind('<Button-1>', lambda e, k=k: self._star_clicked(k))
            self.stars.append(lb)
        lb = tk.Label(sr, text='  clear', font=(UI_FONT, 9), bg=C['card'], fg=C['muted'], cursor='hand2')
        lb.pack(side='left', pady=(6, 0))
        lb.bind('<Button-1>', lambda e: self._star_clicked(0))
        self.faces_btn = ttk.Button(c, text='Name the faces', style='Small.TButton', command=self.photo_faces)
        self.map_btn = ttk.Button(c, text='Show location on a map', style='Small.TButton', command=self.open_map)
        self.caption_lbl = ttk.Label(c, text='', style='Muted.TLabel', wraplength=int(300 * self.ui_scale), justify='left')

        c = self._card(right, 'Tags')
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x')
        self.tag_add = tk.StringVar()
        self.tag_box = self._combo(r, self.tag_add, [''], editable=True)
        self.tag_box.pack(side='left', fill='x', expand=True)
        self.tag_box.bind('<Return>', lambda e: self.add_tags())
        ttk.Button(r, text='Add', style='Small.TButton', command=self.add_tags).pack(side='left', padx=(4, 0))
        self.tag_list = self._scrolled_listbox(c, 6, pady=(6, 0))
        self.tag_list.configure(selectmode='extended')
        self.tag_list.bind('<Delete>', lambda e: self.remove_tags())
        self.tag_list.bind('<Double-Button-1>', lambda e: self._filter_by_tag())
        self._button_row(c, [('Remove', self.remove_tags), ('Filter by it', self._filter_by_tag)])
        ttk.Label(c, text='Comma-separated tags are added to every selected photo. AI tags come from the captions.',
                  style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left').pack(anchor='w', pady=(4, 0))

        c = self._card(right, 'Description')
        self.desc_text = tk.Text(c, height=4, bg=C['input'], fg=C['text'], relief='flat', wrap='word', insertbackground=C['text'],
                                 highlightthickness=1, highlightbackground=C['border'], highlightcolor=C['accent'], font=(UI_FONT, 10))
        self.desc_text.pack(fill='x')
        self._button_row(c, [('Save description', self.save_description), ('Use AI caption', self.use_caption)])

        c = self._card(right, 'Send to')
        for text, cmd in (('Open in RAW Demosaic', self.open_rawdemosaic), ('Batch process in RAW Demosaic…', self.batch_rawdemosaic),
                          ('Stitch in PANOSTITCH', self.open_panostitch), ('Show in Explorer' if WINDOWS else 'Show in folder', self.reveal),
                          ('Find similar photos (AI)', self.find_similar)):
            ttk.Button(c, text=text, command=cmd).pack(fill='x', pady=2)

    # ─── videos
    def _build_videos_tab(self):
        s = self.settings
        tab = ttk.Frame(self.nb, padding=(0, 8, 0, 0))
        self.nb.add(tab, text='  Videos  ')
        self.videos_tab = tab
        left, _ = self._scroll_column(tab, 330)
        right, _ = self._scroll_column(tab, 330, side='right')
        mid = ttk.Frame(tab)
        mid.pack(side='left', fill='both', expand=True, padx=10)

        c = self._card(left, 'Folders')
        self.vtree = self._tree(c, 18)
        self._vtree_sel = None
        self.vtree.bind('<<TreeviewSelect>>', lambda e: self._vtree_selected())
        self.v_recursive = tk.BooleanVar(value=s.get('video_recursive', True))
        ttk.Checkbutton(c, text='Include subfolders', variable=self.v_recursive, style='Card.TCheckbutton',
                        command=lambda: self.refresh_videos(keep=False)).pack(anchor='w', pady=(4, 0))
        ttk.Label(c, text='The videos beside your photos, in the folders you have added: they are catalogued when a folder is '
                          'scanned (Rescan all finds those in folders added before). They stay where they are and play in your '
                          'usual video player.', style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left').pack(anchor='w', pady=(6, 0))
        c = self._card(left, 'Filter')
        self.v_rating = tk.StringVar(value='Any')
        self._row(c, 'Rating', lambda p: self._combo(p, self.v_rating, RATING_FILTER))
        self.v_rating.trace_add('write', lambda *a: self.refresh_videos())
        self._button_row(c, [('Clear filter', lambda: (self.v_rating.set('Any'), self.v_search.set('')))])

        tb = ttk.Frame(mid, style='Card.TFrame', padding=(8, 6))
        tb.pack(fill='x', pady=(0, 8))
        bar = ttk.Frame(tb, style='Card.TFrame')
        bar.pack(fill='x')
        self.v_search = tk.StringVar()
        ttk.Entry(bar, textvariable=self.v_search, width=30).pack(side='left', fill='x', expand=True)
        self.v_search.trace_add('write', lambda *a: self.refresh_videos())
        ttk.Label(bar, text='  file name contains', style='Muted.TLabel').pack(side='left')
        self.v_status = ttk.Label(bar, text='', style='Info.TLabel')
        self.v_status.pack(side='left', padx=(12, 0))
        bar = ttk.Frame(tb, style='Card.TFrame')
        bar.pack(fill='x', pady=(6, 0))
        self.v_sort = tk.StringVar(value=s.get('video_sort') if s.get('video_sort') in L.VIDEO_SORTS else 'Date taken')
        self.v_desc = tk.BooleanVar(value=s.get('video_desc', False))
        ttk.Label(bar, text='Sort', style='Card.TLabel').pack(side='left')
        sc = self._combo(bar, self.v_sort, list(L.VIDEO_SORTS), 11)
        sc.pack(side='left', padx=4)
        sc.bind('<<ComboboxSelected>>', lambda e: self.refresh_videos())
        ttk.Checkbutton(bar, text='Descending', variable=self.v_desc, style='Card.TCheckbutton', command=lambda: self.refresh_videos()).pack(side='left')
        self.v_zoom_var = tk.IntVar(value=max(0, min(len(ZOOMS) - 2, int(s.get('video_zoom', 4)))))
        self.v_zoom_lbl = ttk.Label(bar, text='', style='Muted.TLabel', width=9)
        self.v_zoom_lbl.pack(side='right')
        ttk.Scale(bar, from_=0, to=len(ZOOMS) - 2, variable=self.v_zoom_var, orient='horizontal', length=int(150 * self.ui_scale),
                  command=lambda v: self.vgrid.set_zoom(round(float(v)))).pack(side='right', padx=(4, 4))
        ttk.Label(bar, text='Size', style='Card.TLabel').pack(side='right', padx=(12, 0))

        gc = ttk.Frame(mid, style='Card.TFrame', padding=4)
        gc.pack(fill='both', expand=True)
        self.vgrid = VideoGrid(self, gc)
        self.vgrid.zoom = self.v_zoom_var.get()
        self.video_zoom_changed(self.vgrid.zoom)

        c = self._card(right, 'Selection')
        self.v_title = ttk.Label(c, text='Nothing selected', style='Big.TLabel', wraplength=int(290 * self.ui_scale), justify='left')
        self.v_title.pack(anchor='w')
        self.v_info = ttk.Label(c, text='', style='Muted.TLabel', wraplength=int(300 * self.ui_scale), justify='left')
        self.v_info.pack(anchor='w', pady=(4, 0))
        sr = ttk.Frame(c, style='Card.TFrame'); sr.pack(fill='x', pady=(8, 0))
        self.v_stars = []
        for k in range(1, 6):
            lb = tk.Label(sr, text='★', font=(UI_FONT, 18), bg=C['card'], fg=C['star_off'], cursor='hand2')
            lb.pack(side='left')
            lb.bind('<Button-1>', lambda e, k=k: self.set_video_rating(self.vgrid.selected_ids(), k))
            self.v_stars.append(lb)
        lb = tk.Label(sr, text='  clear', font=(UI_FONT, 9), bg=C['card'], fg=C['muted'], cursor='hand2')
        lb.pack(side='left', pady=(6, 0))
        lb.bind('<Button-1>', lambda e: self.set_video_rating(self.vgrid.selected_ids(), 0))
        c = self._card(right, 'Open')
        for text, cmd in (('Play', lambda: self.play_videos(self.vgrid.selected_ids())),
                          ('Show in Explorer' if WINDOWS else 'Show in folder', self.reveal_video),
                          ('Show the photos in its folder', self.video_folder_photos),
                          ('Remove from library (deleted files)…', self.forget_deleted_videos)):
            ttk.Button(c, text=text, command=cmd).pack(fill='x', pady=2)

    def _refresh_vtree(self):
        """The folders that hold videos (counts include subfolders), under the library's folders."""
        counts = self.cat.video_folder_counts()
        nc = os.path.normcase
        total = defaultdict(int)
        for f, n in counts.items():
            p = f
            while True:
                total[nc(p)] += n
                q = os.path.dirname(p)
                if q == p: break
                p = q
        roots = [r for r in self.cat.roots() if total.get(nc(r))]
        rootset = {nc(r) for r in roots}
        kids = defaultdict(list)
        for f in set(self.cat.folders()) | set(counts):
            if nc(f) not in rootset and total.get(nc(f)): kids[nc(os.path.dirname(f))].append(f)
        t = self.vtree
        opened = {i for i in self._all_items(t) if t.item(i, 'open')} if t.get_children() else {'__first__'}
        t.delete(*t.get_children())
        t.insert('', 'end', iid='__all__', text='All videos', values=(sum(counts.values()),))
        added = set()

        def add(parent, path, label):
            if nc(path) in added: return
            added.add(nc(path))
            t.insert(parent, 'end', iid=path, text=label, values=(total[nc(path)],),
                     open=path in opened or ('__first__' in opened and parent == ''))
            for ch in sorted(kids.get(nc(path), []), key=lambda p: os.path.basename(p).lower()):
                add(path, ch, os.path.basename(ch))
        for r in roots:
            add('', r, r)
        sel = self._vtree_sel or '__all__'
        if not t.exists(sel): sel = '__all__'
        self._vtree_sel = sel
        t.selection_set(sel)

    def _vtree_selected(self):
        s = self.vtree.selection()
        if s and s[0] != self._vtree_sel:
            self._vtree_sel = s[0]
            self.refresh_videos(keep=False)

    def refresh_videos(self, keep=True, tree=False):
        if not hasattr(self, 'vgrid'): return
        if tree: self._refresh_vtree()
        folder = self._vtree_sel if self._vtree_sel not in (None, '__all__') else None
        ids = self.cat.video_ids(folder, self.v_recursive.get(), self.v_search.get().strip(), key_of(RATING_FILTER, self.v_rating.get()),
                                 self.v_sort.get(), self.v_desc.get())
        rows = {k: dict(r) for k, r in self.cat.video_rows(ids).items()}
        any_ = self.cat.q1('SELECT 1 FROM videos LIMIT 1')
        self.vgrid.empty_text = ('Nothing matches.' if any_ else
                                 'No videos yet.\n\nVideos in the folders you add are catalogued when the folder is scanned:\n'
                                 'Rescan all (top right) finds the ones in folders added before.')
        self.vgrid.set_items(ids, rows, keep)
        total = sum(r['duration'] or 0 for r in rows.values())
        self.v_status.configure(text=f'{len(ids)} video{"s" if len(ids) != 1 else ""}' + (f' · {L.fmt_duration(total)}' if total else ''))

    def video_zoom_changed(self, z):
        self.v_zoom_var.set(z)
        self.v_zoom_lbl.configure(text=f'{ZOOMS[z]} px')

    def video_selection_changed(self):
        ids = self.vgrid.selected_ids()
        rows = [self.vgrid.rows[i] for i in ids if i in self.vgrid.rows]
        n = len(rows)
        if not n:
            self.v_title.configure(text='Nothing selected')
            self.v_info.configure(text=f'{len(self.vgrid.ids)} videos shown.\n\nDouble-click (or Enter) plays a video in your usual player. '
                                       '0–5 rate the selected videos; Del removes ones whose files you have deleted.')
        elif n == 1:
            r = rows[0]
            lines = [f'{r["taken"] or "?"}' + ('  (the file\'s date)' if r['taken_src'] == 'file' else '')]
            if r['duration']: lines.append(f'{L.fmt_duration(r["duration"])} long')
            if r['width']: lines.append(f'{r["width"]} × {r["height"]}' + (f' at {r["fps"]:g} fps' if r['fps'] else ''))
            lines += [fmt_size(r['size'] or 0), r['folder']]
            if r['missing']: lines.append('⚠ The file is no longer there (moved or deleted outside the app).')
            elif r['thumb'] == -1: lines.append('No preview: the video could not be read (it may still play).')
            self.v_title.configure(text=r['name'])
            self.v_info.configure(text='\n'.join(lines))
        else:
            dur, size = sum(r['duration'] or 0 for r in rows), sum(r['size'] or 0 for r in rows)
            self.v_title.configure(text=f'{n} videos')
            self.v_info.configure(text=f'{L.fmt_duration(dur)} in all, {L.fmt_bytes(size)}')
        rs = {r['rating'] for r in rows}
        cur = rs.pop() if len(rs) == 1 else 0
        for k, lb in enumerate(self.v_stars, 1):
            lb.configure(fg=C['warn'] if k <= cur else C['star_off'])

    def set_video_rating(self, ids, r):
        if not ids: return
        self.cat.set_video_rating(ids, r)
        for vid in ids:
            if vid in self.vgrid.rows: self.vgrid.rows[vid]['rating'] = r
        self.vgrid.request_redraw()
        self.video_selection_changed()
        self.status.configure(text=f'{len(ids)} video{"s" if len(ids) != 1 else ""} rated {r}★' if r else f'{len(ids)} unrated')

    def _video_paths(self, ids=None):
        rows = self.vgrid.rows
        return [rows[i]['path'] for i in (ids if ids is not None else self.vgrid.selected_ids()) if i in rows]

    def play_videos(self, ids):
        paths = self._video_paths(ids)
        there = [p for p in paths if os.path.exists(p)]
        if paths and not there:
            messagebox.showinfo(APP, 'That video is no longer there (moved or deleted outside the app).'); return
        for p in there[:5]:
            if WINDOWS: os.startfile(p)
            else: subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', p])

    def reveal_video(self):
        p = self._video_paths()
        if p: show_in_explorer(p[0])

    def video_folder_photos(self):
        p = self._video_paths()
        if not p: return
        folder = os.path.dirname(p[0])
        if not self.ftree.exists(folder):
            messagebox.showinfo(APP, f'There are no photos in {folder}.'); return
        self.browse.select(0)
        self.ftree.selection_set(folder)
        self.ftree.see(folder)
        self.nb.select(0)

    def video_menu(self, e):
        if not self.vgrid.selected_ids(): return
        m = self._menu()
        m.add_command(label='Play', command=lambda: self.play_videos(self.vgrid.selected_ids()))
        m.add_command(label='Show in Explorer' if WINDOWS else 'Show in folder', command=self.reveal_video)
        m.add_command(label='Show the photos in its folder', command=self.video_folder_photos)
        rm = self._menu()
        for k in range(6):
            rm.add_command(label='Unrated' if k == 0 else '★' * k, command=lambda k=k: self.set_video_rating(self.vgrid.selected_ids(), k))
        m.add_cascade(label='Rating', menu=rm)
        m.add_separator()
        m.add_command(label='Remove from library (deleted files)…', accelerator='Del', command=self.forget_deleted_videos)
        m.tk_popup(e.x_root, e.y_root)

    def forget_deleted_videos(self):
        """As for photos: only videos whose files have been deleted (in Explorer, say) can be removed; the app never deletes one."""
        ids = self.vgrid.selected_ids()
        if not ids: return
        rows = self.vgrid.rows
        gone = [i for i in ids if i in rows and not os.path.lexists(rows[i]['path'])]
        kept = len(ids) - len(gone)
        if not gone:
            messagebox.showinfo(APP, ('This video\'s file is' if len(ids) == 1 else 'All these files are') + ' still on disk, so it stays in the '
                                'library.\n\nThe app never deletes videos. To delete one, use Show in Explorer and delete the file there; '
                                'then remove it from the library here.')
            return
        what = f'"{rows[gone[0]]["name"]}"' if len(gone) == 1 else f'{len(gone)} videos'
        if not messagebox.askyesno(APP, f'Remove {what} from the library? The file{"s are" if len(gone) != 1 else " is"} no longer on disk.' +
                                        (f'\n\n{kept} of the selected videos are still on disk and stay.' if kept else ''), default='no'):
            return
        n = self.cat.forget_videos(gone)
        self.log('ok', f'removed {n} deleted video{"s" if n != 1 else ""} from the library')
        self.refresh_videos(tree=True)

    # ─── tab 3: people
    def _build_people_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, 8, 0, 0))
        self.nb.add(tab, text='  People  ')
        self.people_tab = tab
        left, _ = self._scroll_column(tab, 330)
        right = ttk.Frame(tab)
        right.pack(side='left', fill='both', expand=True, padx=(10, 0))
        c = self._card(left, 'Which faces')
        self.face_filter = tk.BooleanVar(value=False)
        ttk.Checkbutton(c, text='Only faces in the photos shown on the Library tab', variable=self.face_filter, style='Card.TCheckbutton',
                        command=self.refresh_people).pack(anchor='w')
        self.face_filter_lbl = ttk.Label(c, text='', style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left')
        self.face_filter_lbl.pack(anchor='w', pady=(4, 0))
        c = self._card(left, 'People')
        self.p_list = self._scrolled_listbox(c, 10)
        self.p_list.bind('<<ListboxSelect>>', lambda e: self._people_selected('person'))
        self.p_list.bind('<Button-3>', self._person_menu)
        self._button_row(c, [('Rename…', self.rename_person), ('Show their photos', self.person_photos)])
        self._button_row(c, [('Share names…', self.export_people), ('Import shared…', self.import_people)], pady=(4, 0))
        c = self._card(left, 'Unnamed faces')
        ttk.Label(c, text='Faces found by the AI that nobody has named. Group similar faces, pick a group, select the\n'
                          'faces of one person and name them; other faces like them are then suggested (marked ?).',
                  style='Muted.TLabel', wraplength=int(290 * self.ui_scale), justify='left').pack(anchor='w', pady=(0, 4))
        self.g_list = self._scrolled_listbox(c, 12)
        self.g_list.bind('<<ListboxSelect>>', lambda e: self._people_selected('group'))
        self._button_row(c, [('Group similar faces', self.group_faces), ('Suggest names', self.suggest_names)])

        bar = ttk.Frame(right, style='Card.TFrame', padding=(8, 6))
        bar.pack(fill='x', pady=(0, 8))
        self.face_title = ttk.Label(bar, text='Pick a person or a group on the left.', style='Big.TLabel')
        self.face_title.pack(side='left')
        ttk.Button(bar, text='Show photo', style='Small.TButton', command=lambda: self.fgrid.toggle_single()).pack(side='right')
        ttk.Button(bar, text='Not this person', style='Small.TButton', command=self.unname_faces).pack(side='right', padx=4)
        ttk.Button(bar, text='Confirm', style='Small.TButton', command=self.confirm_faces).pack(side='right')
        ttk.Button(bar, text='Name selected', style='Small.TButton', command=self.name_faces).pack(side='right', padx=4)
        self.face_name = tk.StringVar()
        self.face_name_box = self._combo(bar, self.face_name, [''], 18, editable=True)
        self.face_name_box.pack(side='right')
        self.face_name_box.bind('<Return>', lambda e: self.name_faces())
        gc = ttk.Frame(right, style='Card.TFrame', padding=4)
        gc.pack(fill='both', expand=True)
        self.fgrid = FaceGrid(self, gc)
        self.fgrid.empty_text = 'No faces here yet.\n\nFaces are found when the AI runs (Settings & AI).'
        self._face_source = None

    # ─── tab 3: settings and AI
    def _build_settings_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, 8, 0, 0))
        self.nb.add(tab, text='  Settings & AI  ')
        self.settings_tab = tab
        cols = ttk.Frame(tab)
        cols.pack(fill='both', expand=True)
        left = ttk.Frame(cols); left.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(cols); right.pack(side='left', fill='both', expand=True, padx=(10, 0))

        c = self._card(left, 'Library')
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='Catalog folder', style='Card.TLabel', width=16).pack(side='left')
        ttk.Entry(r, textvariable=self.lib_dir).pack(side='left', fill='x', expand=True)
        ttk.Button(r, text='…', width=3, command=lambda: self._choose_dir(self.lib_dir, 'Catalog folder')).pack(side='left', padx=(4, 0))
        ttk.Label(c, text='Holds catalog.sqlite (ratings, tags, EXIF, faces, AI vectors) and the thumbnails. A change takes\n'
                          'effect when the app is restarted. Back this folder up: it is everything the app knows.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(2, 6))
        ttk.Label(c, text='Folders in the library', style='Card.TLabel').pack(anchor='w')
        self.root_list = self._scrolled_listbox(c, 5, pady=(2, 0))
        self.root_list.configure(selectmode='extended')
        self._button_row(c, [('Add folder…', self.add_folder), ('Rescan selected', self.rescan_selected), ('Remove from library…', self.remove_roots)])
        self._button_row(c, [('Find moved photos…', self.find_moved), ('Forget missing photos', self.forget_missing)], pady=(4, 0))
        ttk.Label(c, text='Removing a folder forgets its photos\' ratings, tags and descriptions; the files are never touched.\n'
                          'Moved or renamed a folder? Find moved photos… reconnects its photos, keeping all of that.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(4, 0))

        c = self._card(left, 'Backup')
        self._button_row(c, [('Back up everything…', self.backup_all), ('Restore from a backup…', self.restore_backup)], pady=(0, 0))
        ttk.Label(c, text='Copies every photo in the library\'s folders (and any other files in them), the catalog — ratings, tags,\n'
                          'descriptions, faces, people, AI data, saved filters — the thumbnails and the settings, e.g. to an external\n'
                          'drive. Backing up to the same place again copies only what is new or changed; nothing is deleted from it.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(4, 0))
        self.backup_lbl = ttk.Label(c, text=self._backup_text(), style='Card.TLabel', justify='left')
        self.backup_lbl.pack(anchor='w', pady=(4, 0))

        c = self._card(left, 'Thumbnails')
        self._row(c, 'RAW thumbnails', lambda p: self._combo(p, self.thumb_mode, THUMB_MODES), 16)
        ttk.Label(c, text='Thumbnails are 128, 512 and 1024 px. A RAW file\'s embedded JPEG is used when it is big enough;\n'
                          'otherwise the RAW data is demosaiced with RCD by RAW Demosaic\'s own engine (Bayer; X-Trans uses\n'
                          'LibRaw\'s 1-pass Markesteijn). Right-click photos → Rebuild thumbnails to redo just those.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(2, 6))
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='Saved as', style='Card.TLabel', width=16).pack(side='left')
        fc = self._combo(r, self.thumb_fmt_lbl, THUMB_FORMAT_LABELS, 30)
        fc.pack(side='left')
        fc.bind('<<ComboboxSelected>>', lambda e: self._thumb_format_changed(True))
        ttk.Label(r, text='  quality', style='Card.TLabel').pack(side='left')
        sp = ttk.Spinbox(r, from_=30, to=100, increment=1, width=5, textvariable=self.thumb_q, command=self._thumb_format_changed)
        sp.pack(side='left', padx=(4, 0))
        sp.bind('<FocusOut>', lambda e: self._thumb_format_changed())
        sp.bind('<Return>', lambda e: self._thumb_format_changed())
        self._button_row(c, [('Estimate the saving', self.estimate_thumbs), ('Recompress existing thumbnails…', self.recompress_thumbs)])
        self._button_row(c, [('Rebuild thumbnails from the originals…', self.rebuild_thumbs_dialog)], pady=(4, 0))
        self.thumb_est_lbl = ttk.Label(c, text='New thumbnails are saved this way. AVIF 65 (the default) and WebP 85 look the same as the JPEG 88\n'
                                               'used before, in about 50% and 65% of the space. Higher quality: bigger files.',
                                       style='Muted.TLabel', justify='left')
        self.thumb_est_lbl.pack(anchor='w', pady=(4, 0))

        c = self._card(left, 'Other apps')
        for label, var, title in (('RAW Demosaic', self.rd_dir, 'RAW Demosaic\'s desktop folder'),
                                  ('PANOSTITCH', self.ps_dir, 'PANOSTITCH\'s desktop folder')):
            r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
            ttk.Label(r, text=label, style='Card.TLabel', width=16).pack(side='left')
            ttk.Entry(r, textvariable=var).pack(side='left', fill='x', expand=True)
            ttk.Button(r, text='…', width=3, command=lambda v=var, t=title: self._choose_dir(v, t)).pack(side='left', padx=(4, 0))
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='Batch settings', style='Card.TLabel', width=16).pack(side='left')
        ttk.Entry(r, textvariable=self.batch_json).pack(side='left', fill='x', expand=True)
        ttk.Button(r, text='…', width=3, command=self._choose_batch_json).pack(side='left', padx=(4, 0))
        ttk.Label(c, text='The folders that hold rawdemosaic_desktop.py and panostitch_desktop.py; each app runs in its own\n'
                          'Python environment. Batch settings: a file saved with RAW Demosaic\'s "Save settings…".',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(2, 0))

        c = self._card(right, 'AI models')
        r = ttk.Frame(c, style='Card.TFrame'); r.pack(fill='x', pady=2)
        ttk.Label(r, text='Models folder', style='Card.TLabel', width=16).pack(side='left')
        ttk.Entry(r, textvariable=self.models_dir).pack(side='left', fill='x', expand=True)
        ttk.Button(r, text='…', width=3, command=lambda: self._choose_dir(self.models_dir, 'AI models folder')).pack(side='left', padx=(4, 0))
        self.device_box = self._row(c, 'Run models on', lambda p: self._combo(p, self.device, ['CPU']), 16)
        self.models_info = ttk.Label(c, text='', style='Card.TLabel', justify='left')
        self.models_info.pack(anchor='w', pady=(6, 0))
        self._button_row(c, [('Download missing models', self.download_models), ('Free GPU memory', self.free_gpu)])
        ttk.Label(c, text='Faces: InsightFace buffalo_l — SCRFD detector + ArcFace (non-commercial licence). Search by meaning:\n'
                          'SigLIP2 so400m. Captions: Florence-2 large. About 6 GB in all; they run on the thumbnails.',
                  style='Muted.TLabel', justify='left').pack(anchor='w', pady=(4, 0))

        c = self._card(right, 'AI on photos')
        ttk.Checkbutton(c, text='Find faces (for People)', variable=self.ai_faces, style='Card.TCheckbutton').pack(anchor='w')
        ttk.Checkbutton(c, text='Image embeddings (for search by meaning and similar photos)', variable=self.ai_embed, style='Card.TCheckbutton').pack(anchor='w')
        ttk.Checkbutton(c, text='Captions and tags', variable=self.ai_caption, style='Card.TCheckbutton').pack(anchor='w')
        ttk.Checkbutton(c, text='Run them automatically on new photos after their thumbnails are made', variable=self.ai_auto,
                        style='Card.TCheckbutton').pack(anchor='w', pady=(6, 0))
        self._button_row(c, [('Run on photos not done yet', lambda: self.run_ai()), ('Redo on selected photos', lambda: self.run_ai(self.grid.selected_ids()))])

        c = self._card(right, 'Library statistics')
        self.stats_lbl = ttk.Label(c, text='', style='Card.TLabel', justify='left')
        self.stats_lbl.pack(anchor='w')

    # ─────────────────────────────── helpers
    def log(self, level, msg):
        self.log_text.configure(state='normal')
        self.log_text.insert('end', time.strftime('%H:%M:%S '), 'time')
        self.log_text.insert('end', msg + '\n', level if level in ('ok', 'err', 'info', 'warn') else '')
        self.log_text.see('end')
        self.log_text.configure(state='disabled')

    def device_key(self):
        return next((k for k, v in self.devices if v == self.device.get()), self.settings.get('device', 'cuda:0'))

    def _probe(self):
        devs = AI.list_devices()
        self.q.put(('call', self._set_devices, devs))

    def _set_devices(self, devs):
        self.devices = devs
        self.device_box.configure(values=[v for _, v in devs])
        want = self.settings.get('device', devs[0][0])
        self.device.set(next((v for k, v in devs if k == want), devs[0][1]))

    def _choose_dir(self, var, title):
        d = filedialog.askdirectory(initialdir=var.get() or None, title=title)
        if d: var.set(os.path.normpath(d))

    def _choose_batch_json(self):
        p = filedialog.askopenfilename(filetypes=[('Settings', '*.json')], initialdir=os.path.dirname(self.batch_json.get()) or None,
                                       title='RAW Demosaic settings for batches')
        if p: self.batch_json.set(os.path.normpath(p))

    def _tab_changed(self):
        tab = self.nb.nametowidget(self.nb.select())
        if tab is self.people_tab: self.refresh_people()
        elif tab is self.videos_tab: self.refresh_videos(tree=True)
        elif tab is self.settings_tab: self.refresh_settings_info()

    # ─────────────────────────────── worker plumbing
    def run_task(self, label, fn, done=None):
        """fn(job) runs on a worker thread; done(result) then runs on the Tk thread."""
        if self.busy:
            messagebox.showinfo(APP, 'Something is already running — wait for it or press Cancel.')
            return False
        self.busy = True
        job = L.Job(log=lambda l, m: self.q.put(('log', l, m)), progress=lambda f, t=None: self.q.put(('progress', f, t)),
                    post=lambda *m: self.q.put(m))
        self.job = job
        self.cancel_btn.configure(state='normal')
        self.progress['value'] = 0
        self.status.configure(text=label + '…')
        t0 = time.time()

        def work():
            try:
                res = fn(job)
                self.q.put(('done', done, res, time.time() - t0))
            except L.Cancelled:
                self.q.put(('cancelled',))
            except Exception as ex:
                msg = str(ex) or type(ex).__name__
                if 'out of memory' in msg.lower(): msg = 'The GPU ran out of memory — press Free GPU memory, or choose the other GPU or the CPU.\n\n' + msg
                self.q.put(('error', msg, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()
        return True

    def cancel(self):
        if self.job:
            self.job.cancel_event.set()
            self.status.configure(text='Cancelling…')

    def _poll(self):
        last_prog, thumbs, ai_ids = None, [], []
        try:
            for _ in range(800):
                m = self.q.get_nowait()
                kind = m[0]
                if kind == 'thumb_img':
                    {'p': self.grid, 'f': self.fgrid, 'v': self.vgrid}[m[1][0]].got(m[1], m[2])
                elif kind == 'log':
                    self.log(m[1], m[2])
                elif kind == 'progress':
                    last_prog = m
                elif kind == 'thumbs':
                    thumbs += m[1]
                elif kind == 'ai':
                    ai_ids += m[1]
                elif kind == 'call':
                    m[1](*m[2:])
                else:
                    last_prog = None
                    self._finish(m)
        except queue.Empty:
            pass
        if last_prog:
            self.progress['value'] = max(0, min(1, last_prog[1])) * 1000
            if last_prog[2]: self.status.configure(text=last_prog[2])
        if thumbs: self._thumbs_ready(thumbs)
        if ai_ids and set(ai_ids) & self.grid.sel: self.selection_changed()
        self.root.after(50, self._poll)

    def _finish(self, m):
        self.busy = False
        self.job = None
        self.cancel_btn.configure(state='disabled')
        kind = m[0]
        if kind == 'done':
            _, cb, res, dt = m
            self.progress['value'] = 1000
            self.status.configure(text=f'Done in {dt:.1f} s.')
            if cb:
                try: cb(res)
                except Exception as ex:
                    self.log('err', f'{ex}'); traceback.print_exc()
        elif kind == 'cancelled':
            self.progress['value'] = 0
            self.status.configure(text='Cancelled.')
            self.log('warn', 'cancelled')
            self.refresh_all()
        else:
            self.progress['value'] = 0
            self.status.configure(text='Failed: ' + m[1].splitlines()[0])
            self.log('err', m[1])
            print(m[2])
            messagebox.showerror(APP, m[1])
            self.refresh_all()

    def _thumbs_ready(self, pids):
        rows = self.cat.rows(pids, 'id, thumb')
        for pid, r in rows.items():
            if pid in self.grid.rows: self.grid.rows[pid]['thumb'] = r['thumb']
        self.grid.invalidate(pids)

    # ─────────────────────────────── refreshing
    def refresh_all(self):
        self.refresh_lists()
        self._tree_spec = object()
        self.refresh()
        self.refresh_videos(tree=True)

    def refresh_lists(self):
        tags = self.cat.all_tags()
        self.tag_box.configure(values=tags)
        self.f_tagpick_box.configure(values=['(add a tag)'] + tags)
        self.f_camera_box.configure(values=[''] + self.cat.distinct('camera'))
        self.f_lens_box.configure(values=[''] + self.cat.distinct('lens'))
        self.kind_filter = KIND_FILTER + L.file_types(self.cat.distinct('ext'))
        self.f_kind_box.configure(values=[l for l, _ in self.kind_filter])
        self.persons = {r['name']: r['id'] for r in self.cat.q('SELECT id, name FROM persons ORDER BY name COLLATE NOCASE')}
        self.f_person_box.configure(values=[''] + list(self.persons))
        self.face_name_box.configure(values=list(self.persons))
        self.vfilters = self.cat.saved_filters()
        sel = self.vlist.curselection()
        self.vlist.delete(0, 'end')
        for name, spec in self.vfilters: self.vlist.insert('end', f'{name}   —   {L.describe(spec)}')
        if sel and sel[0] < len(self.vfilters): self.vlist.selection_set(sel[0])
        self.root_list.delete(0, 'end')
        for r in self.cat.roots(): self.root_list.insert('end', r)

    def collect_spec(self):
        sp = {}
        r = key_of(RATING_FILTER, self.f_rating.get())
        if r == 'unrated': sp['rating_exact'] = 0
        elif r: sp['rating_min'] = r
        tags = [t.strip() for t in self.f_tags.get().split(',') if t.strip()]
        if tags: sp['tags'], sp['tag_mode'] = tags, self.f_tagmode.get()
        for k, v in (('camera', self.f_camera), ('lens', self.f_lens)):
            if v.get(): sp[k] = v.get()
        if self.f_person.get() in self.persons:
            sp['person'], sp['person_name'] = self.persons[self.f_person.get()], self.f_person.get()
        for k, (lo, hi), parse in (('iso', self.f_iso, float), ('aperture', self.f_ap, float), ('focal', self.f_focal, float),
                                   ('exposure', self.f_exp, L.parse_shutter)):
            a, b = num_or_none(lo.get(), parse), num_or_none(hi.get(), parse)
            if a is not None or b is not None: sp[k] = [a, b]
        d0, d1 = self.f_date[0].get().strip(), self.f_date[1].get().strip()
        if d0: sp['date_from'] = d0
        if d1: sp['date_to'] = d1
        g = key_of(GPS_FILTER, self.f_gps.get())
        if g is not None: sp['gps'] = g
        k = key_of(self.kind_filter, self.f_kind.get())
        if k: sp['kind'] = k
        if self.search_mode.get() == SEARCH_MODES[0] and self.search_var.get().strip():
            sp['text'] = self.search_var.get().strip()
        return sp

    def apply_spec(self, sp):
        self._loading_filter = True
        try:
            self.f_rating.set('Unrated' if sp.get('rating_exact') == 0 else label_of(RATING_FILTER, sp.get('rating_min')))
            self.f_tags.set(', '.join(sp.get('tags') or []))
            self.f_tagmode.set(sp.get('tag_mode', 'all'))
            self.f_camera.set(sp.get('camera', '')); self.f_lens.set(sp.get('lens', ''))
            self.f_person.set(sp.get('person_name', '') if sp.get('person_name') in self.persons else '')
            for k, (lo, hi) in (('iso', self.f_iso), ('aperture', self.f_ap), ('focal', self.f_focal), ('exposure', self.f_exp)):
                a, b = (list(sp.get(k) or []) + [None, None])[:2]
                fmt = (lambda v: L.fmt_exposure(v).replace(' s', '')) if k == 'exposure' else (lambda v: f'{v:g}')
                lo.set('' if a is None else fmt(a)); hi.set('' if b is None else fmt(b))
            self.f_date[0].set(sp.get('date_from', '')); self.f_date[1].set(sp.get('date_to', ''))
            self.f_gps.set(label_of(GPS_FILTER, sp.get('gps')))
            kind = sp.get('kind')
            if kind and kind not in [v for _, v in self.kind_filter]:   # a saved filter's type no longer catalogued: still offer it
                self.kind_filter.append((L.kind_label(kind), kind))
                self.f_kind_box.configure(values=[l for l, _ in self.kind_filter])
            self.f_kind.set(label_of(self.kind_filter, kind))
            if self.search_mode.get() == SEARCH_MODES[0]: self.search_var.set(sp.get('text', ''))
        finally:
            self._loading_filter = False
        self.refresh(keep=False)

    def clear_filter(self):
        self.apply_spec({})

    def _filter_changed(self):
        if self._loading_filter: return
        if self._filter_due: self.root.after_cancel(self._filter_due)
        self._filter_due = self.root.after(350, lambda: self.refresh(keep=True))

    def _pick_filter_tag(self):
        t = self.f_tagpick.get()
        self.f_tagpick.set('(add a tag)')
        if not t or t == '(add a tag)': return
        cur = [x.strip() for x in self.f_tags.get().split(',') if x.strip()]
        if t not in cur: self.f_tags.set(', '.join(cur + [t]))

    def refresh(self, keep=True):
        self._filter_due = None
        spec = self.collect_spec()
        try:
            if self.results:
                ranked = [i for i, _ in self.results[1]]
                ids = self.cat.query_ids(spec, None, ids=ranked)
            else:
                ids = self.cat.query_ids(spec, self.scope, self.sort.get(), self.desc.get())
        except Exception as ex:
            self.status.configure(text=f'Filter error: {ex}')
            return
        rows = {k: dict(r) for k, r in self.cat.rows(ids, 'id, name, rating, is_raw, thumb, missing, taken, focus').items()}
        self.grid.empty_text = ('Nothing matches.' if self.cat.roots() else
                                'No photos yet.\n\nAdd folder… (top right) catalogues a folder and its subfolders.\nThe photos stay where they are.')
        self.grid.set_items(ids, rows, keep)
        if spec != self._tree_spec:
            self._tree_spec = spec
            self.refresh_trees()
        what = self.results[0] if self.results else self._scope_label()
        self.status.configure(text=f'{len(ids)} photo{"s" if len(ids) != 1 else ""} · {what} · {L.describe(spec)}')

    def _scope_label(self):
        sc = self.scope
        if not sc: return 'whole library'
        if sc['kind'] == 'folder': return sc['path'] + (' and subfolders' if sc.get('recursive', True) else '')
        return sc.get('prefix') or 'all dates'

    def refresh_trees(self):
        spec = self._tree_spec if isinstance(self._tree_spec, dict) else self.collect_spec()
        # folders, with counts that include subfolders
        counts = self.cat.folder_counts(spec)
        roots, folders = self.cat.roots(), self.cat.folders()
        nc = os.path.normcase
        total = defaultdict(int)
        for f, n in counts.items():
            p = f
            while True:
                total[nc(p)] += n
                q = os.path.dirname(p)
                if q == p: break
                p = q
        rootset = {nc(r) for r in roots}
        kids = defaultdict(list)
        for f in folders:
            if nc(f) not in rootset: kids[nc(os.path.dirname(f))].append(f)
        t = self.ftree
        opened = {i for i in self._all_items(t) if t.item(i, 'open')} if t.get_children() else {'__first__'}
        sel = t.selection()
        self._quiet_tree = True
        t.delete(*t.get_children())
        t.insert('', 'end', iid='__all__', text='All photos', values=(sum(counts.values()),))

        def add(parent, path, label):
            n = total.get(nc(path), 0)
            t.insert(parent, 'end', iid=path, text=label, values=(n or '',), tags=() if n else ('empty',),
                     open=path in opened or ('__first__' in opened and parent == ''))
            for ch in sorted(kids.get(nc(path), []), key=lambda p: os.path.basename(p).lower()):
                add(path, ch, os.path.basename(ch))
        for r in roots:
            add('', r, r)
        # dates: year > month > day, newest first
        dc = self.cat.date_counts(spec)
        d = self.dtree
        dopened = {i for i in self._all_items(d) if d.item(i, 'open')}
        dsel = d.selection()
        d.delete(*d.get_children())
        d.insert('', 'end', iid='d:', text='All dates', values=(sum(n for _, n in dc),))
        years = defaultdict(lambda: defaultdict(list))
        for day, n in dc:
            if day: years[day[:4]][day[5:7]].append((day, n))
        for y in sorted(years, reverse=True):
            d.insert('', 'end', iid=f'd:{y}', text=y, values=(sum(n for m in years[y].values() for _, n in m),), open=f'd:{y}' in dopened)
            for mo in sorted(years[y], reverse=True):
                days = years[y][mo]
                d.insert(f'd:{y}', 'end', iid=f'd:{y}-{mo}', text=calendar.month_name[int(mo)] if mo.isdigit() and 1 <= int(mo) <= 12 else mo,
                         values=(sum(n for _, n in days),), open=f'd:{y}-{mo}' in dopened)
                for day, n in sorted(days, reverse=True):
                    try:
                        wd = calendar.day_abbr[calendar.weekday(int(day[:4]), int(day[5:7]), int(day[8:10]))]
                    except ValueError:
                        wd = ''
                    d.insert(f'd:{y}-{mo}', 'end', iid=f'd:{day}', text=f'{int(day[8:10])} {wd}', values=(n,))
        for tree, s in ((t, sel), (d, dsel)):
            if s and tree.exists(s[0]):
                tree.selection_set(s[0]); tree.see(s[0])
        self.root.after_idle(lambda: setattr(self, '_quiet_tree', False))

    @staticmethod
    def _all_items(t, parent=''):
        out = []
        for i in t.get_children(parent):
            out.append(i); out += App._all_items(t, i)
        return out

    def _scope_changed(self):
        if getattr(self, '_quiet_tree', False): return
        tab = self.browse.index('current')
        scope = None
        if tab == 0:
            s = self.ftree.selection()
            if s and s[0] != '__all__': scope = {'kind': 'folder', 'path': s[0], 'recursive': self.recursive.get()}
        elif tab == 1:
            s = self.dtree.selection()
            if s and s[0] != 'd:': scope = {'kind': 'date', 'prefix': s[0][2:]}
        if scope != self.scope or self.results:
            self.scope = scope
            self.results = None
            self._show_results_label()
            self.refresh(keep=False)

    def _virtual_selected(self):
        s = self.vlist.curselection()
        if not s or s[0] >= len(self.vfilters): return
        self.scope, self.results = None, None
        self._show_results_label()
        self.apply_spec(self.vfilters[s[0]][1])

    def save_virtual(self):
        spec = self.collect_spec()
        name = simpledialog.askstring(APP, f'Name of the virtual folder\n({L.describe(spec)}):', parent=self.root)
        if not name: return
        self.cat.save_filter(name.strip(), spec)
        self.refresh_lists()
        self.browse.select(2)
        self.log('ok', f'virtual folder "{name.strip()}" saved')

    def update_virtual(self):
        s = self.vlist.curselection()
        if not s: return
        name = self.vfilters[s[0]][0]
        self.cat.save_filter(name, self.collect_spec())
        self.refresh_lists()
        self.log('ok', f'virtual folder "{name}" now uses the current filter')

    def delete_virtual(self):
        s = self.vlist.curselection()
        if not s: return
        name = self.vfilters[s[0]][0]
        if messagebox.askyesno(APP, f'Delete the virtual folder "{name}"? (Only the saved filter goes; no photos are affected.)'):
            self.cat.delete_filter(name)
            self.refresh_lists()

    def _folder_menu(self, e):
        iid = self.ftree.identify_row(e.y)
        if not iid or iid == '__all__': return
        self.ftree.selection_set(iid)
        m = self._menu()
        m.add_command(label='Open folder', command=lambda: open_folder(iid))
        m.add_command(label='Rescan this folder', command=lambda: self._rescan([iid]))
        m.tk_popup(e.x_root, e.y_root)

    def _menu(self):
        return tk.Menu(self.root, tearoff=0, bg=C['card2'], fg=C['text'], activebackground=C['accent'], activeforeground='#000',
                       relief='flat', bd=1)

    # ─────────────────────────────── grid
    def zoom_changed(self, z):
        self.zoom_var.set(z)
        self.zoom_lbl.configure(text='one photo' if ZOOMS[z] == 0 else f'{ZOOMS[z]} px')

    def grid_menu(self, e):
        ids = self.grid.selected_ids()
        if not ids: return
        m = self._menu()
        rm = self._menu()
        for k in range(6):
            rm.add_command(label='Unrated' if k == 0 else '★' * k, command=lambda k=k: self.set_rating(self.grid.selected_ids(), k))
        m.add_cascade(label='Rating', menu=rm)
        m.add_command(label='Add tags…', command=lambda: self.tag_box.focus_set())
        m.add_command(label='Name the faces…', command=self.photo_faces)
        m.add_separator()
        m.add_command(label='Open in RAW Demosaic', command=self.open_rawdemosaic)
        m.add_command(label='Batch process in RAW Demosaic…', command=self.batch_rawdemosaic)
        m.add_command(label='Stitch in PANOSTITCH', command=self.open_panostitch)
        m.add_separator()
        m.add_command(label='Open with the default app', command=self.open_default)
        m.add_command(label='Show in Explorer' if WINDOWS else 'Show in folder', command=self.reveal)
        m.add_command(label='Find similar photos (AI)', command=self.find_similar)
        m.add_separator()
        m.add_command(label='Rebuild thumbnails', command=self.rebuild_thumbs)
        m.add_command(label='Run AI again', command=lambda: self.run_ai(self.grid.selected_ids()))
        m.add_separator()
        m.add_command(label='Remove from library (deleted files)…', accelerator='Del', command=self.forget_deleted)
        m.tk_popup(e.x_root, e.y_root)

    def forget_deleted(self):
        """Forget the selected photos whose files have been deleted (in Explorer, say). The app never deletes a file, and a
        photo whose file is still there stays: forgetting it would only lose its tags until the next scan adds it again."""
        ids = self.grid.selected_ids()
        if not ids: return
        rows = self.cat.rows(ids, 'id, name, path')
        gone = [i for i in ids if i in rows and not os.path.lexists(rows[i]['path'])]
        kept = len(ids) - len(gone)
        if not gone:
            messagebox.showinfo(APP, ('This photo\'s file is' if len(ids) == 1 else 'All these files are') + ' still on disk, so it stays in the '
                                'library.\n\nThe app never deletes photos. To delete one, use Show in Explorer and delete the file there; '
                                'then remove it from the library here.')
            return
        what = f'"{rows[gone[0]]["name"]}"' if len(gone) == 1 else f'{len(gone)} photos'
        if not messagebox.askyesno(APP, f'Remove {what} from the library? The file{"s are" if len(gone) != 1 else " is"} no longer on disk; '
                                        f'the catalog forgets {"their" if len(gone) != 1 else "its"} rating, tags, description and faces.' +
                                        (f'\n\n{kept} of the selected photos are still on disk and stay.' if kept else ''), default='no'):
            return
        n = self.cat.forget_photos(gone)
        self.log('ok', f'removed {n} deleted photo{"s" if n != 1 else ""} from the library')
        self.refresh()
        self.refresh_trees()
        self.refresh_people()

    def selection_changed(self):
        if self._sel_due: self.root.after_cancel(self._sel_due)
        self._sel_due = self.root.after(60, self._show_selection)

    def _show_selection(self):
        self._sel_due = None
        ids = self.grid.selected_ids()
        n = len(ids)
        self.faces_btn.pack_forget()
        self.map_btn.pack_forget()
        self.caption_lbl.pack_forget()
        self._desc_mixed = False
        self.desc_text.delete('1.0', 'end')
        self.tag_list.delete(0, 'end')
        self._tag_names = []
        if not n:
            self.sel_title.configure(text='Nothing selected')
            self.sel_info.configure(text=f'{len(self.grid.ids)} photos shown.\n\nClick selects; Ctrl+click and Shift+click add; drag draws a box. '
                                         f'Keys 0–5 rate, Enter or double-click shows one photo, Ctrl+wheel resizes, right-click for more.')
            self._paint_stars(None)
            self._sel_rows = {}
            return
        rows = self.cat.rows(ids[:20000])
        self._sel_rows = rows
        ratings = {r['rating'] for r in rows.values()}
        self._paint_stars(ratings.pop() if len(ratings) == 1 else None)
        if n == 1:
            r = rows.get(ids[0])
            if r is None: return
            self.sel_title.configure(text=r['name'])
            lines = [r['folder'], '']
            lines.append(f'Taken {r["taken"] or "?"}' + {'file': ' (file date: no EXIF date)', 'datetime': ' (when the file was written: no capture date)',
                                                          'original': ' (from the original it was made from)'}.get(r['taken_src'], ''))
            gear = ' · '.join(x for x in (r['camera'], r['lens']) if x)
            if gear: lines.append(gear)
            exp = [L.fmt_exposure(r['exposure']), f'f/{r["aperture"]:g}' if r['aperture'] else '', f'ISO {r["iso"]}' if r['iso'] else '',
                   (f'{r["focal"]:g} mm' + (f' ({r["focal35"]:g} mm equiv.)' if r['focal35'] and abs(r['focal35'] - r['focal']) > 0.5 else '')) if r['focal'] else '']
            if any(exp): lines.append(' · '.join(x for x in exp if x))
            if r['width']: lines.append(f'{r["width"]} × {r["height"]} ({r["width"] * r["height"] / 1e6:.1f} MP) · {fmt_size(r["size"] or 0)}')
            src = {'preview': 'embedded preview', 'rcd': 'RCD demosaic', 'libraw': 'LibRaw', 'image': 'the image'}.get(r['thumb_src'], 'not made yet' if r['thumb'] == 0 else 'failed')
            lines.append(('RAW · ' if r['is_raw'] else '') + f'thumbnail from {src}')
            if r['lat'] is not None:
                lines.append(f'GPS {r["lat"]:.5f}, {r["lon"]:.5f}' + (f', {r["alt"]:.0f} m' if r['alt'] is not None else ''))
            faces = self.cat.q('SELECT p.name FROM faces f LEFT JOIN persons p ON p.id = f.person_id WHERE f.photo_id = ?', (ids[0],))
            if faces:
                named = sorted({f['name'] for f in faces if f['name']})
                lines.append(f'{len(faces)} face{"s" if len(faces) != 1 else ""}' + (': ' + ', '.join(named) if named else ''))
            if r['missing']: lines.append('⚠ The file is no longer there (moved or deleted outside the app).')
            self.sel_info.configure(text='\n'.join(lines))
            if faces:
                self.faces_btn.configure(text='Name the face' if len(faces) == 1 else f'Name the {len(faces)} faces')
                self.faces_btn.pack(anchor='w', pady=(6, 0))
            if r['lat'] is not None: self.map_btn.pack(anchor='w', pady=(6, 0))
            if r['caption']:
                self.caption_lbl.configure(text='AI caption: ' + r['caption'])
                self.caption_lbl.pack(anchor='w', pady=(6, 0))
            self.desc_text.insert('1.0', r['description'] or '')
        else:
            self.sel_title.configure(text=f'{n} photos selected')
            dates = sorted(r['taken'] for r in rows.values() if r['taken'])
            raw = sum(r['is_raw'] for r in rows.values())
            lines = []
            if dates: lines.append(f'{dates[0][:10]} → {dates[-1][:10]}')
            lines.append(f'{raw} RAW, {n - raw} other')
            cams = sorted({r['camera'] for r in rows.values() if r['camera']})
            if cams: lines.append(', '.join(cams[:4]) + (' …' if len(cams) > 4 else ''))
            lines.append('\nRating, tags and description apply to all of them.')
            self.sel_info.configure(text='\n'.join(lines))
            descs = {r['description'] for r in rows.values()}
            if len(descs) == 1:
                self.desc_text.insert('1.0', descs.pop())
            else:
                self._desc_mixed = True
                self.desc_text.insert('1.0', '(different on these photos — saving sets them all to what is written here)')
        self._tag_people = set()
        for name, cnt, src in self.cat.tag_counts(ids):
            self._tag_names.append(name)
            if src == {'person'}: self._tag_people.add(name)
            self.tag_list.insert('end', f'{name}' + (f'   {cnt}/{n}' if n > 1 else '') +
                                 {frozenset({'ai'}): '   · AI', frozenset({'person'}): '   · person'}.get(frozenset(src), ''))

    def _paint_stars(self, r):
        for k, lb in enumerate(self.stars, 1):
            lb.configure(fg=C['warn'] if r and k <= r else C['star_off'])

    def _star_clicked(self, k):
        ids = self.grid.selected_ids()
        if not ids: return
        cur = {r['rating'] for r in self._sel_rows.values()}
        self.set_rating(ids, 0 if cur == {k} else k)

    def set_rating(self, ids, r):
        self.cat.set_rating(ids, r)
        for pid in ids:
            if pid in self.grid.rows: self.grid.rows[pid]['rating'] = r
        self.grid.request_redraw()
        if set(ids) & self.grid.sel: self.selection_changed()
        self.status.configure(text=f'{len(ids)} photo{"s" if len(ids) != 1 else ""} rated {r}★' if r else f'{len(ids)} unrated')

    def add_tags(self):
        ids = self.grid.selected_ids()
        names = [t.strip() for t in self.tag_add.get().split(',') if t.strip()]
        if not ids or not names: return
        self.cat.add_tags(ids, names)
        self.tag_add.set('')
        self.refresh_lists()
        self.selection_changed()
        self.log('ok', f'tagged {len(ids)} photo{"s" if len(ids) != 1 else ""}: {", ".join(names)}')

    def remove_tags(self):
        ids = self.grid.selected_ids()
        names = [self._tag_names[i] for i in self.tag_list.curselection()]
        if not ids or not names: return
        people = [n for n in names if n in self._tag_people]
        if people:
            messagebox.showinfo(APP, f'{", ".join(people)}: a person\'s name comes from the faces named on the People tab. '
                                     'To take it off a photo, select the face there and press "Not this person".')
        self.cat.remove_tags(ids, names)
        self.refresh_lists()
        self.selection_changed()

    def _filter_by_tag(self):
        s = self.tag_list.curselection()
        if s: self.f_tags.set(self._tag_names[s[0]])

    def save_description(self):
        ids = self.grid.selected_ids()
        if not ids: return
        text = self.desc_text.get('1.0', 'end').strip()
        if self._desc_mixed and text.startswith('(different on these photos'): return
        self.cat.set_description(ids, text)
        self.log('ok', f'description saved for {len(ids)} photo{"s" if len(ids) != 1 else ""}')
        self.selection_changed()

    def use_caption(self):
        ids = self.grid.selected_ids()
        rows = [r for r in self._sel_rows.values() if r['caption']]
        if not rows: return
        with self.cat.tx() as c:
            c.executemany("UPDATE photos SET description = caption WHERE id = ? AND caption != ''", [(r['id'],) for r in rows])
        self.log('ok', f'AI caption copied to the description of {len(rows)} photo{"s" if len(rows) != 1 else ""}')
        self.selection_changed()

    def open_map(self):
        ids = self.grid.selected_ids()
        r = self._sel_rows.get(ids[0]) if ids else None
        if r and r['lat'] is not None:
            import webbrowser
            webbrowser.open(f'https://www.openstreetmap.org/?mlat={r["lat"]:.6f}&mlon={r["lon"]:.6f}#map=15/{r["lat"]:.6f}/{r["lon"]:.6f}')

    def _paths(self, ids=None):
        ids = self.grid.selected_ids() if ids is None else ids
        rows = self.cat.rows(ids, 'id, path, missing')
        return [rows[i]['path'] for i in ids if i in rows and not rows[i]['missing']]

    def reveal(self):
        p = self._paths()
        if p: show_in_explorer(p[0])

    def open_default(self):
        for p in self._paths()[:10]:
            if WINDOWS: os.startfile(p)
            else: subprocess.Popen(['xdg-open', p])

    # ─────────────────────────────── search
    def search(self):
        text = self.search_var.get().strip()
        if self.search_mode.get() == SEARCH_MODES[0]:
            self.refresh(keep=False); return
        if not text: return
        self.status.configure(text=f'Searching for "{text}" (the first search loads SigLIP2)…')
        ai = self._ai()

        def work():
            try:
                hits = ai.search_text(text)
                self.q.put(('call', self._show_results, f'meaning: "{text}"', hits))
            except Exception as ex:
                self.q.put(('call', self._search_failed, ex))
        threading.Thread(target=work, daemon=True).start()

    def find_similar(self):
        ids = self.grid.selected_ids()
        if not ids: return
        hits = self._ai().search_similar(ids[0])
        if not hits:
            messagebox.showinfo(APP, 'This photo has no image embedding yet — run the AI on it (Settings & AI).'); return
        name = (self.grid.rows.get(ids[0]) or {}).get('name', '')
        self._show_results(f'similar to {name}', hits)

    def _search_failed(self, ex):
        self.status.configure(text=f'Search failed: {ex}')
        self.log('err', f'search: {ex}')

    def _show_results(self, label, hits):
        self.results = (label, hits)
        self._show_results_label()
        self.nb.select(0)
        self.refresh(keep=False)
        if not hits: self.log('warn', f'{label}: nothing found (have image embeddings been made? Settings & AI)')

    def _show_results_label(self):
        if self.results:
            self.results_lbl.configure(text=f'{len(self.results[1])} results · {self.results[0]}')
            self.results_clear.pack(side='left', padx=(6, 0))
        else:
            self.results_lbl.configure(text='')
            self.results_clear.pack_forget()

    def clear_results(self):
        self.results = None
        self._show_results_label()
        self.refresh(keep=False)

    # ─────────────────────────────── adding and scanning
    def add_folder(self):
        d = filedialog.askdirectory(initialdir=self.settings.get('add_dir'), title='Folder to add to the library (with its subfolders)')
        if not d: return
        d = os.path.normpath(d)
        self.settings['add_dir'] = os.path.dirname(d)
        lib = os.path.normcase(self.cat.dir)
        if os.path.normcase(d) == lib or lib.startswith(os.path.normcase(d).rstrip(os.sep) + os.sep):
            self.log('info', 'the library\'s own folder (thumbnails) is skipped while scanning')
        root = self.cat.add_root(d)
        self.refresh_lists()
        self._rescan([root] if os.path.normcase(root) == os.path.normcase(d) else [d])

    def rescan_all(self):
        roots = self.cat.roots()
        if not roots:
            self.add_folder(); return
        self._rescan(roots)

    def rescan_selected(self):
        roots = [self.root_list.get(i) for i in self.root_list.curselection()]
        if roots: self._rescan(roots)

    def _rescan(self, folders, first=None, label='Scanning', done=None):
        """Scan folders, make the new photos' thumbnails (and run the AI on them if that's on). first(job), when given,
        runs before and returns the folders to scan instead."""
        min_prev, rd = self.min_preview(), self.rd_dir.get().strip()
        faces, embed, caption, auto = self.ai_faces.get(), self.ai_embed.get(), self.ai_caption.get(), self.ai_auto.get()
        ai = self._ai() if auto and (faces or embed or caption) else None

        def fn(job):
            new = []
            for f in (first(job) if first else folders):
                ids = self.cat.scan(f, job)
                job.post('call', self.refresh_all)
                self.cat.make_thumbnails(ids, job, min_prev, rd)
                new += ids
            if ai and new:
                have = ai.present()
                f, e, c = faces and have['faces'], embed and have['siglip'], caption and have['florence']
                want = (L.AI_FACES if f else 0) | (L.AI_EMBED if e else 0) | (L.AI_CAPTION if c else 0)
                if want:
                    rows = self.cat.rows(new, 'id, thumb, ai')
                    todo = [i for i in new if i in rows and rows[i]['thumb'] == 1 and rows[i]['ai'] & want != want]
                    ai.run(todo, job, f, e, c)
                else:
                    job.log('warn', 'AI skipped: its models are not downloaded yet (Settings & AI)')
            return len(new)
        self.run_task(label, fn, done=lambda n: (self.refresh_all(), self.refresh_settings_info(), done and done()))

    def remove_roots(self):
        roots = [self.root_list.get(i) for i in self.root_list.curselection()]
        if not roots: return
        n = sum(self.cat.q1('SELECT COUNT(*) FROM photos WHERE ' + L._under('path', r)[0], L._under('path', r)[1])[0] for r in roots)
        if not messagebox.askyesno(APP, f'Remove {", ".join(roots)} from the library?\n\nThe catalog forgets {n} photos — their ratings, tags, '
                                        f'descriptions, faces and AI data. The files on disk are not touched.'):
            return
        for r in roots: self.cat.remove_root(r)
        self.scope = None
        self.refresh_all()
        self.refresh_people()
        self.log('ok', f'removed {len(roots)} folder{"s" if len(roots) != 1 else ""} from the library ({n} photos forgotten)')

    def find_moved(self):
        d = filedialog.askdirectory(initialdir=self.settings.get('add_dir'),
                                    title='Where are the moved photos now? (its subfolders are searched too)')
        if not d: return
        d = os.path.normpath(d)
        out = {}

        def first(job):
            r = out['r'] = self.cat.find_moved(d, job)
            if not r['lost']: return []
            moved = r['by_name'] + r['by_exif']
            job.log('ok' if moved else 'warn', f'{moved} of {r["lost"]} missing photos found in {d}' +
                    (f' ({r["by_exif"]} renamed)' if r['by_exif'] else '') +
                    (f', {r["merged"]} merged with their copy catalogued after the move' if r['merged'] else ''))
            if r['root_added']: job.log('info', f'{r["root_added"]} added to the library folders')
            return [d] if self.cat.root_of(d) else []   # then catalogue whatever else is there, inside the library's folders only

        def report():
            r = out.get('r')
            if not r: return
            if not r['lost']:
                messagebox.showinfo(APP, 'No catalogued photo is missing, so there is nothing to find.\n\n'
                                         'To add the photos in this folder to the library, use Add folder….'); return
            moved = r['by_name'] + r['by_exif']
            msg = f'{moved} of the {r["lost"]} missing photos were found in\n{d}\nand keep their thumbnails, ratings, tags, faces and AI data.'
            if r['by_exif']: msg += f'\n\n{r["by_exif"]} of them had been renamed (matched by size, date taken, camera and pixel size).'
            if r['merged']: msg += (f'\n\n{r["merged"]} had already been catalogued again at the new place: each pair was merged into the '
                                    'original entry, keeping ratings, tags and descriptions from both.')
            if r['ambiguous']: msg += f'\n\n{r["ambiguous"]} could have been more than one file, so they were left alone.'
            if r['still_missing']: msg += (f'\n\n{r["still_missing"]} are still missing: they may be in another folder (run Find moved photos… '
                                           'again there) or deleted (Forget missing photos).')
            messagebox.showinfo(APP, msg)
        self._rescan([], first=first, label='Finding moved photos', done=report)

    # ─── backup and restore
    def _backup_text(self):
        b = self.settings.get('last_backup')
        return f'Last backup: {b["when"]} to {b["folder"]}' if b else 'Not backed up yet.'

    def backup_all(self):
        last = self.settings.get('last_backup') or {}
        d = filedialog.askdirectory(initialdir=os.path.dirname(last['folder']) if last.get('folder') else None,
                                    title='Back up the library to… (e.g. an external drive)')
        if not d: return
        bdir = L.backup_folder(d)
        roots, n = self.cat.roots(), self.cat.stats()['n']
        again = L.read_backup(bdir)
        if not messagebox.askokcancel(APP, f'Back up the {n} photos in {len(roots)} folder{"s" if len(roots) != 1 else ""}, the catalog, the thumbnails '
                                           f'and the settings to\n\n{bdir}?\n\n' +
                                           (f'It was last backed up there on {again["made"]}: only new and changed files are copied.' if again else
                                            'The first backup copies everything, which can take a while; after that only new and changed files are copied.') +
                                           ' Nothing is deleted from the backup.'):
            return
        self._save_settings()             # so the copy of the settings is up to date

        def done(r):
            self.settings['last_backup'] = dict(folder=r['folder'], when=datetime.now().strftime('%Y-%m-%d %H:%M'))
            self.backup_lbl.configure(text=self._backup_text())
            self.log('ok', f'backed up to {r["folder"]}: {r["copied"]} files copied ({L.fmt_bytes(r["bytes"])}), {r["skipped"]} already there')
            msg = (f'Backed up to\n{r["folder"]}\n\n{r["files"]} files ({L.fmt_bytes(r["total"])}) for {r["photos"]} photos, plus the catalog and settings.\n'
                   f'{r["copied"]} copied now ({L.fmt_bytes(r["bytes"])}), {r["skipped"]} were already there.')
            if r['failed']: msg += f'\n\n{r["failed"]} files could not be copied: see the log.'
            if r['absent']: msg += '\n\nNot backed up (not there — a drive not connected?):\n' + '\n'.join(r['absent'])
            (messagebox.showwarning if r['failed'] or r['absent'] else messagebox.showinfo)(APP, msg)
        self.run_task('Backing up', lambda job: self.cat.backup(d, job, [(SETTINGS_PATH, os.path.join('Settings', os.path.basename(SETTINGS_PATH)))]), done)

    def restore_backup(self):
        d = filedialog.askdirectory(title='Choose the backup to restore (the "Photo Library backup" folder)')
        if not d: return
        d = os.path.normpath(d)
        bdir = next((x for x in (d, os.path.join(d, L.BACKUP_NAME)) if L.read_backup(x)), None)
        if not bdir:
            messagebox.showerror(APP, f'{d} is not a Photo Library backup: choose the folder that holds {L.BACKUP_MANIFEST}.'); return
        man = L.read_backup(bdir)
        where = '\n'.join('   ' + e['path'] for e in man['roots'])
        ans = messagebox.askyesnocancel(APP, f'Backup of {man["made"]}: {man.get("photos", "?")} photos from\n{where}\n\n'
                                             'Put the photos back in these folders?\n\nYes: the original folders (files already there are left alone).\n'
                                             'No: choose a new place for them (e.g. a new drive).')
        if ans is None: return
        photos_to = None
        if ans is False:
            photos_to = filedialog.askdirectory(title='Where should the photos go? (each library folder gets its own folder in it)')
            if not photos_to: return
            photos_to = os.path.normpath(photos_to)
        base = os.path.join(os.path.dirname(self.cat.dir), 'library restored ' + man['made'][:10])
        lib, k = base, 2
        while os.path.exists(lib) and os.listdir(lib): lib, k = f'{base} ({k})', k + 1
        if not messagebox.askokcancel(APP, f'Restore the photos to {"their original folders" if photos_to is None else photos_to}, and the catalog and '
                                           f'thumbnails to a new library folder:\n\n{lib}\n\nPhoto Library then opens the restored library. Your current '
                                           f'one stays in {self.cat.dir}: switch back with Catalog folder above.'):
            return

        def done(r):
            self.log('ok', f'restored {r["copied"]} files ({L.fmt_bytes(r["bytes"])}), {r["skipped"]} already there; library in {r["library"]}')
            self.lib_dir.set(r['library'])
            self._save_settings()
            msg = (f'Restored {r["copied"]} files ({L.fmt_bytes(r["bytes"])}); {r["skipped"]} were already there and left alone.')
            if r['failed']: msg += f'\n{r["failed"]} files could not be copied: see the log.'
            if r['gone']: msg += '\n\nThe backup had no copy of:\n' + '\n'.join(r['gone'])
            if messagebox.askyesno(APP, msg + f'\n\nRestart Photo Library now to open the restored library?\n({r["library"]})'):
                self.on_close()
                subprocess.Popen([sys.executable, os.path.abspath(__file__)], cwd=HERE)
        self.run_task('Restoring the backup', lambda job: L.restore_backup(bdir, lib, photos_to, job), done)

    def forget_missing(self):
        n = self.cat.q1('SELECT COUNT(*) FROM photos WHERE missing = 1')[0]
        if not n:
            messagebox.showinfo(APP, 'No catalogued photo is missing.'); return
        if messagebox.askyesno(APP, f'{n} catalogued photos are no longer on disk. Forget them (and their ratings and tags)?'):
            self.cat.forget_missing()
            self.refresh_all()
            self.refresh_people()

    def rebuild_thumbs(self):
        ids = self.grid.selected_ids()
        if not ids: return
        with self.cat.tx() as c:
            c.executemany('UPDATE photos SET thumb = 0 WHERE id = ?', [(i,) for i in ids])
        for i in ids:
            if i in self.grid.rows: self.grid.rows[i]['thumb'] = 0
        self.grid.invalidate(ids)
        min_prev, rd = self.min_preview(), self.rd_dir.get().strip()
        self.run_task('Thumbnails', lambda job: self.cat.make_thumbnails(ids, job, min_prev, rd))

    # ─────────────────────────────── AI
    def _ai(self):
        md, dev = self.models_dir.get().strip() or AI.DEFAULT_MODELS, self.device_key()
        if self.ai is None: self.ai = AI.AI(self.cat, md, dev)
        else: self.ai.configure(md, dev)
        return self.ai

    def run_ai(self, ids=None):
        f, e, c = self.ai_faces.get(), self.ai_embed.get(), self.ai_caption.get()
        if not (f or e or c):
            messagebox.showinfo(APP, 'Tick at least one of faces, embeddings or captions (Settings & AI).'); return
        ai = self._ai()
        have = ai.present()
        missing = [n for n, on, k in (('faces', f, 'faces'), ('SigLIP2', e, 'siglip'), ('Florence-2', c, 'florence')) if on and not have[k]]
        if missing:
            if messagebox.askyesno(APP, f'Not downloaded yet: {", ".join(missing)}. Download the missing models now?'):
                self.download_models()
            return
        want = (L.AI_FACES if f else 0) | (L.AI_EMBED if e else 0) | (L.AI_CAPTION if c else 0)

        def fn(job):
            if ids is None:
                todo = [r[0] for r in self.cat.q('SELECT id FROM photos WHERE thumb = 1 AND missing = 0 AND (ai & ?) != ? ORDER BY id', (want, want))]
            else:
                rows = self.cat.rows(ids, 'id, thumb')
                todo = [i for i in ids if i in rows and rows[i]['thumb'] == 1]
            job.log('info', f'AI on {len(todo)} photos')
            ai.run(todo, job, f, e, c)
            return len(todo)
        self.run_task('AI', fn, done=lambda n: (self.refresh_lists(), self.refresh_settings_info(), self.selection_changed()))

    def download_models(self):
        md = self.models_dir.get().strip() or AI.DEFAULT_MODELS
        which = [k for k, on in (('faces', self.ai_faces.get()), ('siglip', self.ai_embed.get()), ('florence', self.ai_caption.get())) if on] \
            or ['faces', 'siglip', 'florence']
        ok = False
        if 'faces' in which and not AI.SM.present(md)['faces']:
            ok = messagebox.askyesno(APP, AI.SM.FACES_NOTICE + '\n\nDownload them for non-commercial use?\n'
                                     '(No: the other models are still downloaded; People then stays empty.)')
        self.run_task('Downloading models', lambda job: AI.SM.download(md, which, job.log, accept_noncommercial=ok),
                      done=lambda r: self.refresh_settings_info())

    def free_gpu(self):
        if self.ai: self.ai.unload()
        self.log('info', 'AI models unloaded')

    def refresh_settings_info(self):
        have = AI.SM.present(self.models_dir.get().strip() or AI.DEFAULT_MODELS)
        self.models_info.configure(text='\n'.join(f'{"✓" if have[k] else "✗"}  {label}' for k, label in
                                                  (('faces', 'faces — buffalo_l (SCRFD + ArcFace)'), ('siglip', 'search by meaning — SigLIP2'),
                                                   ('florence', 'captions — Florence-2'))))
        st = self.cat.stats()
        nf = self.cat.q1('SELECT COUNT(*) FROM faces')[0]
        npers = self.cat.q1('SELECT COUNT(*) FROM persons')[0]
        self.stats_lbl.configure(text=f'{st["n"]} photos ({st["raw"]} RAW) in {len(self.cat.roots())} folder{"s" if len(self.cat.roots()) != 1 else ""}\n'
                                      f'{st["th"]} with thumbnails, {st["miss"]} missing on disk\n'
                                      f'{self.cat.q1("SELECT COUNT(*) FROM videos")[0]} videos\n'
                                      f'AI: {st["f"]} searched for faces ({nf} found, {npers} people named), {st["e"]} embedded, {st["c"]} captioned\n'
                                      f'Catalog: {self.cat.db_path}')

    # ─────────────────────────────── people
    def refresh_people(self):
        self.cat.sync_person_tags()   # after every naming, confirming, renaming or "not this person"
        self.selection_changed()
        allowed = self._face_photos()
        if allowed is None:
            self.face_filter_lbl.configure(text='Tick to see only the faces in photos you have filtered on the Library tab '
                                                '(by date, camera, tags, folder …) — then name them in bulk.')
            self._people = self.cat.q('SELECT p.id, p.name, COUNT(f.id) AS n, SUM(f.assigned = \'auto\') AS auto, '
                                      '(SELECT COUNT(*) FROM person_refs r WHERE r.person_id = p.id) AS shared FROM persons p '
                                      'LEFT JOIN faces f ON f.person_id = p.id GROUP BY p.id ORDER BY p.name COLLATE NOCASE')
            n_un = self.cat.q1('SELECT COUNT(*) FROM faces WHERE person_id IS NULL')[0]
            self._groups = [(None, n_un)] + [(r[0], r[1]) for r in self.cat.q(
                'SELECT cluster, COUNT(*) AS n FROM faces WHERE person_id IS NULL AND cluster IS NOT NULL GROUP BY cluster HAVING n > 1 ORDER BY n DESC LIMIT 1000')]
        else:   # counted here, over the faces of the photos shown only; people with none of them are left out
            what = self.results[0] if self.results else self._scope_label()
            self.face_filter_lbl.configure(text=f'{len(allowed)} photo{"s" if len(allowed) != 1 else ""} · {what} · {L.describe(self.collect_spec())}')
            n, auto, n_un, groups = defaultdict(int), defaultdict(int), 0, defaultdict(int)
            for pid, photo, assigned, cluster in self.cat.q('SELECT person_id, photo_id, assigned, cluster FROM faces'):
                if photo not in allowed: continue
                if pid is None:
                    n_un += 1
                    if cluster is not None: groups[cluster] += 1
                else:
                    n[pid] += 1; auto[pid] += assigned == 'auto'
            self._people = [{'id': r['id'], 'name': r['name'], 'n': n[r['id']], 'auto': auto[r['id']], 'shared': 0}
                            for r in self.cat.q('SELECT id, name FROM persons ORDER BY name COLLATE NOCASE') if n[r['id']]]
            self._groups = [(None, n_un)] + sorted(((c, k) for c, k in groups.items() if k > 1), key=lambda g: -g[1])[:1000]
        self.p_list.delete(0, 'end')
        for r in self._people:
            self.p_list.insert('end', f'{r["name"]}   ({r["n"]}' + (f', {r["auto"]} to check' if r['auto'] else '') + ')' +
                               (f'   +{r["shared"]} shared' if r['shared'] else ''))
        self.g_list.delete(0, 'end')
        for cid, n in self._groups:
            self.g_list.insert('end', f'All unnamed faces   ({n})' if cid is None else f'Group of {n}')
        self.refresh_lists()
        if self._face_source: self._load_faces(*self._face_source)

    def _people_selected(self, kind):
        lb = self.p_list if kind == 'person' else self.g_list
        s = lb.curselection()
        if not s: return
        (self.g_list if kind == 'person' else self.p_list).selection_clear(0, 'end')
        if kind == 'person':
            r = self._people[s[0]]
            self.face_name.set(r['name'])
            self._load_faces('person', r['id'], r['name'])
        else:
            cid, n = self._groups[s[0]]
            self._load_faces('group', cid, 'All unnamed faces' if cid is None else f'Group of {n}')

    def _load_faces(self, kind, key, title, keep=True):
        self._face_source = (kind, key, title)
        if kind == 'person':
            rows = self.cat.q("SELECT id, photo_id, x0, y0, x1, y1, assigned FROM faces WHERE person_id = ? ORDER BY assigned = 'auto' DESC, id", (key,))
        elif key is None:
            rows = self.cat.q('SELECT id, photo_id, x0, y0, x1, y1, assigned FROM faces WHERE person_id IS NULL ORDER BY cluster, id'
                              + ('' if self._face_photos() is not None else ' LIMIT 20000'))
        elif kind == 'photos':   # every face in these photos, named or not, left to right
            rows = self._q_in('SELECT f.id, f.photo_id, f.x0, f.y0, f.x1, f.y1, f.assigned, p.name AS person FROM faces f '
                              'LEFT JOIN persons p ON p.id = f.person_id WHERE f.photo_id IN ({})', key)
            order = {p: i for i, p in enumerate(key)}
            rows.sort(key=lambda r: (order[r['photo_id']], r['x0']))
        else:
            rows = self.cat.q('SELECT id, photo_id, x0, y0, x1, y1, assigned FROM faces WHERE person_id IS NULL AND cluster = ? ORDER BY id', (key,))
        allowed = self._face_photos() if kind != 'photos' else None
        if allowed is not None:
            rows = [r for r in rows if r['photo_id'] in allowed][:20000]
            title += ' in the photos shown'
        self.face_title.configure(text=f'{title} — {len(rows)} face{"s" if len(rows) != 1 else ""}')
        self.fgrid.set_items([r['id'] for r in rows], {r['id']: dict(r) for r in rows}, keep)
        return rows

    def _face_photos(self):
        """The photo ids faces are limited to (those the Library tab shows), or None for every face."""
        return set(self.grid.ids) if self.face_filter.get() else None

    def _q_in(self, sql, ids):
        """sql with 'IN ({})' run over ids in chunks (SQLite allows only so many parameters)."""
        out = []
        for k in range(0, len(ids), 900):
            part = list(ids[k:k + 900])
            out += self.cat.q(sql.format(','.join('?' * len(part))), part)
        return out

    def photo_faces(self):
        """The People tab showing the faces in the selected photos, ready to name."""
        ids = self.grid.selected_ids()[:5000]
        if not ids: return
        n = len(ids)
        if not self._q_in('SELECT id FROM faces WHERE photo_id IN ({})', ids):
            searched = len(self._q_in(f'SELECT id FROM photos WHERE ai & {L.AI_FACES} > 0 AND id IN ({{}})', ids))
            messagebox.showinfo(APP, ('No faces were found in this photo.' if n == 1 else 'No faces were found in these photos.') if searched == n else
                                ('This photo has' if n == 1 else f'{n - searched} of these photos have') + ' not been searched for faces yet: '
                                'right-click → Run AI again (with "Find faces" ticked in Settings & AI).')
            return
        self.p_list.selection_clear(0, 'end')
        self.g_list.selection_clear(0, 'end')
        self.face_name.set('')
        title = f'Faces in {self.cat.q1("SELECT name FROM photos WHERE id = ?", (ids[0],))[0]}' if n == 1 else f'Faces in {n} photos'
        self._load_faces('photos', tuple(ids), title, keep=False)
        self.nb.select(self.people_tab)
        self._next_unnamed()
        self.face_name_box.focus_set()

    def _next_unnamed(self, after=None):
        """Select the next unnamed face of the photos shown (after the face `after`), ready for a name."""
        ids = self.fgrid.ids
        start = ids.index(after) + 1 if after in ids else 0
        nxt = next((i for i in ids[start:] + ids[:start] if not self.fgrid.rows[i].get('person')), None)
        if nxt is None: return
        self.fgrid.select_ids([nxt])
        self.fgrid.ensure_visible(self.fgrid.pos[nxt])
        self.face_name.set('')

    def face_selection_changed(self):
        """Picking a named face in a photo's faces puts its name in the box, to correct or reuse."""
        ids = self.fgrid.selected_ids()
        r = self.fgrid.rows.get(ids[0]) if len(ids) == 1 else None
        if r and r.get('person'): self.face_name.set(r['person'])

    def name_faces(self):
        ids = self.fgrid.selected_ids()
        name = self.face_name.get().strip()
        if not ids:
            messagebox.showinfo(APP, 'Select the faces of one person first (click, Ctrl+click, Shift+click or drag).'); return
        if not name:
            messagebox.showinfo(APP, 'Type the person\'s name in the box first.'); return
        AI.name_faces(self.cat, ids, name)
        n = AI.suggest_people(self.cat)
        self.log('ok', f'{len(ids)} face{"s" if len(ids) != 1 else ""} named {name}' + (f'; {n} other faces suggested (marked ?)' if n else ''))
        self.refresh_people()
        if self._face_source and self._face_source[0] == 'photos': self._next_unnamed(ids[-1])

    def confirm_faces(self):
        ids = self.fgrid.selected_ids() or [i for i in self.fgrid.ids if self.fgrid.rows[i].get('assigned') == 'auto']
        with self.cat.tx() as c:
            c.executemany("UPDATE faces SET assigned = 'user' WHERE id = ? AND person_id IS NOT NULL", [(i,) for i in ids])
        self.refresh_people()

    def unname_faces(self):
        ids = self.fgrid.selected_ids()
        if not ids: return
        AI.unname_faces(self.cat, ids)
        self.refresh_people()

    def rename_person(self):
        s = self.p_list.curselection()
        if not s: return
        r = self._people[s[0]]
        name = simpledialog.askstring(APP, 'New name:', initialvalue=r['name'], parent=self.root)
        if not name or name.strip() == r['name']: return
        other = self.cat.q1('SELECT id FROM persons WHERE name = ? AND id != ?', (name.strip(), r['id']))
        with self.cat.tx() as c:
            if other:   # the same person under two names: merge
                c.execute('UPDATE faces SET person_id = ? WHERE person_id = ?', (other[0], r['id']))
                c.execute('UPDATE person_refs SET person_id = ? WHERE person_id = ?', (other[0], r['id']))
                c.execute('DELETE FROM persons WHERE id = ?', (r['id'],))
            else:
                c.execute('UPDATE persons SET name = ? WHERE id = ?', (name.strip(), r['id']))
        self.refresh_people()

    def export_people(self):
        rows = self.cat.q("SELECT p.id, p.name, (SELECT COUNT(*) FROM faces f WHERE f.person_id = p.id AND f.assigned = 'user') AS n, "
                          '(SELECT COUNT(*) FROM person_refs r WHERE r.person_id = p.id) AS shared FROM persons p ORDER BY p.name COLLATE NOCASE')
        rows = [r for r in rows if r['n'] or r['shared']]
        if not rows:
            messagebox.showinfo(APP, 'Name some faces first: the file holds the faces you have named (confirmed ones only).'); return
        w = tk.Toplevel(self.root, bg=C['card'], padx=14, pady=12)
        w.title('Share names'); w.transient(self.root)
        ttk.Label(w, text='Share names with another Photo Library', style='Big.TLabel').pack(anchor='w')
        ttk.Label(w, text='Saves the people you pick as a small file: their names and up to '
                          f'{AI.SHARE_MAX} face vectors each (the numbers face matching uses — no photos, face pictures or file '
                          'names). Imported into another Photo Library, it suggests these names for the faces in its photos.\n\n'
                          'Anyone with the file can recognise these people in their own photos: give it only to people you trust.',
                  style='Muted.TLabel', wraplength=int(420 * self.ui_scale), justify='left').pack(anchor='w', pady=(4, 8))
        lb = self._scrolled_listbox(w, min(14, max(4, len(rows))), fill='both', expand=True)
        lb.configure(selectmode='extended')
        for r in rows:
            lb.insert('end', f'{r["name"]}   ({r["n"]} named' + (f', {r["shared"]} shared with you' if r['shared'] else '') + ')')
        lb.selection_set(0, 'end')

        def save():
            pick = [rows[i]['id'] for i in lb.curselection()]
            if not pick: return
            path = filedialog.asksaveasfilename(parent=w, title='Save the names and faces', defaultextension='.json',
                                                initialfile='people.json', filetypes=[('Photo Library people', '*.json')])
            if not path: return
            n_p, n_f = AI.export_people(self.cat, path, pick)
            w.destroy()
            self.log('ok', f'{n_p} people ({n_f} face vectors) saved to {path}')
        self._button_row(w, [('Select all', lambda: lb.selection_set(0, 'end')), ('Save…', save), ('Cancel', w.destroy)], pady=(8, 0))
        w.grab_set()

    def import_people(self):
        path = filedialog.askopenfilename(title='Names and faces shared from another Photo Library',
                                          filetypes=[('Photo Library people', '*.json'), ('All files', '*.*')])
        if not path: return
        try:
            n_p, n_f, n_s = AI.import_people(self.cat, path)
        except (ValueError, OSError) as ex:
            messagebox.showerror(APP, f'Could not read {os.path.basename(path)}:\n{ex}'); return
        self.log('ok', f'{n_p} people imported ({n_f} new face vectors); {n_s} faces here suggested (marked ?)')
        self.refresh_people()
        messagebox.showinfo(APP, f'{n_p} people added from {os.path.basename(path)}.\n\n'
                                 f'{n_s} faces in your photos look like them and are now suggested (marked ?): pick a person on the '
                                 'left and Confirm the right ones, or Not this person for the others. Photos searched for faces '
                                 'later get suggestions too (Suggest names).')

    def _person_menu(self, e):
        i = self.p_list.nearest(e.y)
        if i < 0 or i >= len(self._people): return
        self.p_list.selection_clear(0, 'end'); self.p_list.selection_set(i)
        self._people_selected('person')
        r = self._people[i]
        m = self._menu()
        m.add_command(label='Rename…', command=self.rename_person)
        m.add_command(label='Show their photos', command=self.person_photos)
        if r['shared']:
            m.add_separator()
            m.add_command(label=f'Forget the {r["shared"]} faces shared for {r["name"]}', command=lambda: self.forget_shared(r))
        m.add_separator()
        m.add_command(label=f'Delete {r["name"]}…', command=lambda: self.delete_person(r))
        m.tk_popup(e.x_root, e.y_root)

    def delete_person(self, r):
        """Delete a person: their faces become unnamed (to be named again), the faces shared for them go, and their name
        comes off their photos. A sum to work out first makes it deliberate."""
        n, shared = r['n'] or 0, r['shared'] or 0
        a, b = random.randint(12, 49), random.randint(12, 49)
        ans = simpledialog.askstring(APP, f'Delete {r["name"]}?\n\n'
                                          f'Their {n} face{"s" if n != 1 else ""} become unnamed'
                                          + (f' and the {shared} face{"s" if shared != 1 else ""} shared for them {"are" if shared != 1 else "is"} forgotten' if shared else '') +
                                          f', and "{r["name"]}" comes off their photos. The photos themselves stay.\n\n'
                                          f'To be sure, what is {a} + {b}?', parent=self.root)
        if ans is None: return
        if ans.strip() != str(a + b):
            messagebox.showinfo(APP, f'{ans.strip() or "Nothing"} isn\'t {a} + {b}, so {r["name"]} was not deleted.'); return
        with self.cat.tx() as c:
            c.execute('UPDATE faces SET person_id = NULL, assigned = NULL WHERE person_id = ?', (r['id'],))
            c.execute('DELETE FROM person_refs WHERE person_id = ?', (r['id'],))
            c.execute('DELETE FROM persons WHERE id = ?', (r['id'],))
        self.log('ok', f'deleted {r["name"]}: {n} face{"s" if n != 1 else ""} unnamed')
        self.refresh_people()
        self.refresh()

    def forget_shared(self, r):
        if not messagebox.askyesno(APP, f'Forget the faces of {r["name"]} that were shared with you?\n\n'
                                        'Faces you named or confirmed yourself stay; unconfirmed suggestions are made again.'): return
        n = AI.forget_shared(self.cat, [r['id']])
        self.log('ok', f'shared faces of {r["name"]} forgotten; {n} faces suggested again')
        self.refresh_people()

    def person_photos(self):
        s = self.p_list.curselection()
        if not s: return
        self.scope, self.results = None, None
        self._show_results_label()
        self.apply_spec({'person': self._people[s[0]]['id'], 'person_name': self._people[s[0]]['name']})
        self.nb.select(0)

    def show_face_photo(self, fid):
        r = self.fgrid.rows.get(fid)
        if not r: return
        self._show_results('a face\'s photo', [(r['photo_id'], 1.0)])
        self.grid.select_ids([r['photo_id']])
        self.grid.toggle_single(0)

    def group_faces(self):
        self.run_task('Grouping faces', lambda job: AI.group_faces(self.cat),
                      done=lambda n: (self.log('ok', f'unnamed faces in {n} groups (single faces included)'), self.refresh_people()))

    def suggest_names(self):
        n = AI.suggest_people(self.cat)
        self.log('ok', f'{n} unnamed faces matched to people you have named (marked ?)' if n else 'no new matches')
        self.refresh_people()

    # ─────────────────────────────── other apps
    def _send_list(self, app, paths):
        d = os.path.join(self.cat.dir, 'send')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f'{app}_{time.strftime("%Y%m%d_%H%M%S")}.txt')
        with open(p, 'w', encoding='utf-8') as f:
            f.write('\n'.join(paths))
        return p

    def _clean_send_lists(self):
        d = os.path.join(self.cat.dir, 'send')
        try:
            for f in os.listdir(d):
                p = os.path.join(d, f)
                if time.time() - os.path.getmtime(p) > 86400: os.remove(p)
        except OSError:
            pass

    def _launch(self, name, folder, script, pythons, args):
        target = os.path.join(folder, script)
        if not os.path.isfile(target):
            messagebox.showerror(APP, f'{script} is not in {folder} — set {name}\'s folder in Settings & AI.'); return False
        if L.IN_SUITE:   # every app shares the release folder's environment
            pythons = [os.path.join(L.SUITE, '.venv', 'Scripts', 'pythonw.exe') if WINDOWS else os.path.join(L.SUITE, '.venv-linux', 'bin', 'python')]
        py = next((p for p in pythons if os.path.isfile(p)), None)
        if not py:
            messagebox.showerror(APP, f'{name}\'s Python environment was not found (looked for {pythons[0]}). Run its installer first.'); return False
        subprocess.Popen([py, target] + args, cwd=folder)
        return True

    def _rawdemosaic(self, extra):
        paths = self._paths()
        if not paths: return
        d = self.rd_dir.get().strip() or L.DEFAULT_RAWDEMOSAIC
        app_root = os.path.dirname(d)
        pys = ([os.path.join(app_root, '.venv', 'Scripts', 'pythonw.exe'), os.path.join(d, '.venv', 'Scripts', 'pythonw.exe')] if WINDOWS else
               [os.path.join(app_root, '.venv-linux', 'bin', 'python'), os.path.join(app_root, '.venv', 'bin', 'python')])
        if self._launch('RAW Demosaic', d, 'rawdemosaic_desktop.py', pys, extra + ['--list', self._send_list('rawdemosaic', paths)]):
            self.log('ok', f'{len(paths)} file{"s" if len(paths) != 1 else ""} sent to RAW Demosaic' + (' for batch processing' if '--process' in extra else ''))

    def open_rawdemosaic(self):
        self._rawdemosaic([])

    def batch_rawdemosaic(self):
        paths = self._paths()
        if not paths: return
        cur = self.batch_json.get().strip()
        p = filedialog.askopenfilename(filetypes=[('Settings', '*.json')], initialdir=os.path.dirname(cur) if cur else None,
                                       initialfile=os.path.basename(cur) if cur else None, title='RAW Demosaic settings for this batch')
        if not p: return
        self.batch_json.set(os.path.normpath(p))
        if not messagebox.askyesno(APP, f'Process {len(paths)} file{"s" if len(paths) != 1 else ""} in RAW Demosaic with {os.path.basename(p)}?\n\n'
                                        'RAW Demosaic opens with them loaded and these settings applied, and starts "Process all". '
                                        'Results are saved where the settings say (next to each photo when they name no output folder); '
                                        'rescan here afterwards to catalogue them.'):
            return
        self._rawdemosaic(['--settings', os.path.normpath(p), '--process'])

    def _developed(self, path):
        """For a RAW file, the newest image beside it whose name starts with the RAW's (e.g. _DSC4471.tif,
        _DSC4471_developed.tif) — PANOSTITCH reads images, not RAW files."""
        d, stem = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0].lower()
        try:
            cands = [os.path.join(d, f) for f in os.listdir(d)
                     if f.lower().endswith(PANO_EXTS) and os.path.splitext(f)[0].lower().startswith(stem)
                     and not os.path.splitext(f)[0].lower().startswith(stem + '_col') and '_preview' not in f.lower()]
        except OSError:
            return None
        if not cands: return None
        return max(cands, key=lambda p: (os.path.splitext(p)[0].lower() == os.path.join(d, stem).lower(),
                                         os.path.splitext(p)[1].lower() in ('.tif', '.tiff'), os.path.getmtime(p)))

    def open_panostitch(self):
        paths = self._paths()
        if not paths: return
        out, raw_missing = [], []
        for p in paths:
            if p.lower().endswith(L.RAW_EXTS):
                dev = self._developed(p)
                if dev: out.append(dev)
                else: raw_missing.append(os.path.basename(p))
            else:
                out.append(p)
        out = list(dict.fromkeys(out))
        if raw_missing:
            msg = (f'PANOSTITCH reads images, not RAW files. {len(raw_missing)} RAW file{"s have" if len(raw_missing) != 1 else " has"} no developed '
                   f'image beside {"them" if len(raw_missing) != 1 else "it"} ({", ".join(raw_missing[:5])}{" …" if len(raw_missing) > 5 else ""}).\n\n'
                   'Develop them first (Batch process in RAW Demosaic), rescan, then send them again.')
            if len(out) < 2:
                messagebox.showinfo(APP, msg); return
            if not messagebox.askyesno(APP, msg + f'\n\nSend the other {len(out)} images now?'): return
        if len(out) < 2:
            messagebox.showinfo(APP, 'Select at least two photos to stitch.'); return
        d = self.ps_dir.get().strip() or DEFAULT_PANOSTITCH
        pys = [os.path.join(d, '.venv', 'Scripts', 'pythonw.exe')] if WINDOWS else [os.path.join(d, '.venv-linux', 'bin', 'python')]
        if self._launch('PANOSTITCH', d, 'panostitch_desktop.py', pys, ['--list', self._send_list('panostitch', out)]):
            self.log('ok', f'{len(out)} images sent to PANOSTITCH')

    # ─────────────────────────────── shutdown
    def on_close(self):
        if self.busy and not messagebox.askyesno(APP, 'Something is still running. Quit anyway?'):
            return
        if self.job: self.job.cancel_event.set()
        self._save_settings()
        self.root.destroy()


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # crisp text on scaled displays
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
