"""Dark theme and antialiased rounded controls for the clip editor.

Tk has no rounded or translucent widgets, so shapes are drawn with Pillow at
four times the size and scaled down. Text stays native for crisp rendering.
"""
from __future__ import annotations
import ctypes
from ctypes import wintypes
from functools import lru_cache
import math
import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageTk

BG = '#14161b'
CARD = '#1c1f26'
RAISED = '#292d37'
HOVER = '#343946'
LANE = '#22262e'
STAGE = '#0d0e12'
TEXT = '#eceef3'
DIM = '#9098a7'
FAINT = '#5c6473'
RED = '#fa5d61'
RED_HOVER = '#ff7478'
RED_SOFT = '#46292f'
RED_TEXT = '#ff9698'
FONT = 'Microsoft YaHei UI'
DIGITS = 'Segoe UI'

# Strokes on a 32-unit grid: ('line' | 'fill', points), ('arc', box, start, end), ('ring' | 'disc', box).
ICONS = {
    'plus': [('line', (16, 7), (16, 25)), ('line', (7, 16), (25, 16))],
    'minus': [('line', (7, 16), (25, 16))],
    'play': [('fill', (11, 6), (26, 16), (11, 26))],
    'pause': [('fill', (9, 7), (13, 7), (13, 25), (9, 25)), ('fill', (19, 7), (23, 7), (23, 25), (19, 25))],
    'back': [('line', (20, 8), (12, 16), (20, 24))],
    'next': [('line', (12, 8), (20, 16), (12, 24))],
    'undo': [('line', (11, 6), (5, 12), (11, 18)), ('line', (5, 12), (19, 12)), ('arc', (12, 12, 26, 26), -90, 90), ('line', (19, 26), (12, 26))],
    'redo': [('line', (21, 6), (27, 12), (21, 18)), ('line', (27, 12), (13, 12)), ('arc', (6, 12, 20, 26), 90, 270), ('line', (13, 26), (20, 26))],
    'scissors': [('ring', (4, 19, 12, 27)), ('ring', (20, 19, 28, 27)), ('line', (10, 20), (22, 4)), ('line', (22, 20), (10, 4))],
    'cut_left': [('line', (19, 5), (19, 27)), ('line', (13, 10), (7, 16), (13, 22)), ('line', (24, 9), (27, 9), (27, 23), (24, 23))],
    'cut_right': [('line', (13, 5), (13, 27)), ('line', (19, 10), (25, 16), (19, 22)), ('line', (8, 9), (5, 9), (5, 23), (8, 23))],
    'trash': [('line', (5, 9), (27, 9)), ('line', (12, 9), (12, 5), (20, 5), (20, 9)), ('line', (8, 9), (10, 27), (22, 27), (24, 9)),
              ('line', (14, 14), (14, 22)), ('line', (18, 14), (18, 22))],
    'text': [('line', (6, 10), (6, 6), (26, 6), (26, 10)), ('line', (16, 6), (16, 26)), ('line', (12, 26), (20, 26))],
    'export': [('line', (16, 20), (16, 5)), ('line', (10, 11), (16, 5), (22, 11)), ('line', (6, 18), (6, 26), (26, 26), (26, 18))],
    'crop': [('line', (9, 3), (9, 23), (29, 23)), ('line', (3, 9), (23, 9), (23, 29))],
    'fit': [('line', (4, 7), (4, 25)), ('line', (28, 7), (28, 25)), ('line', (8, 16), (24, 16)), ('line', (12, 12), (8, 16), (12, 20)),
            ('line', (20, 12), (24, 16), (20, 20))],
    'film': [('line', (4, 6), (28, 6), (28, 26), (4, 26), (4, 6)), ('line', (10, 6), (10, 26)), ('line', (22, 6), (22, 26)),
             ('line', (4, 13), (10, 13)), ('line', (4, 19), (10, 19)), ('line', (22, 13), (28, 13)), ('line', (22, 19), (28, 19))],
    'sound': [('fill', (5, 12), (9, 12), (15, 7), (15, 25), (9, 20), (5, 20)), ('arc', (12, 10, 24, 22), -55, 55), ('arc', (9, 5, 30, 27), -50, 50)],
    'sound_off': [('fill', (5, 12), (9, 12), (15, 7), (15, 25), (9, 20), (5, 20)), ('line', (21, 12), (28, 20)), ('line', (28, 12), (21, 20))],
    'eye': [('arc', (2, 9, 30, 37), 215, 325), ('arc', (2, -5, 30, 23), 35, 145), ('ring', (12, 12, 20, 20))],
    'eye_off': [('arc', (2, 9, 30, 37), 215, 325), ('arc', (2, -5, 30, 23), 35, 145), ('line', (7, 26), (25, 6))],
    'music': [('ring', (5, 20, 13, 28)), ('ring', (19, 17, 27, 25)), ('line', (13, 24), (13, 8), (27, 4), (27, 21))],
    'check': [('line', (6, 17), (13, 24), (26, 9))],
    'folder': [('line', (4, 25), (4, 7), (12, 7), (15, 11), (28, 11), (28, 25), (4, 25))],
}


@lru_cache(maxsize=256)
def icon_image(name, size, color, weight=2.1):
    zoom = 4
    unit = size * zoom / 32
    image = Image.new('RGBA', (size * zoom, size * zoom))
    draw = ImageDraw.Draw(image)
    width = max(1, round(weight * unit))
    for kind, *data in ICONS[name]:
        if kind == 'line':
            points = [(x * unit, y * unit) for x, y in data]
            draw.line(points, fill=color, width=width, joint='curve')
            for x, y in (points[0], points[-1]):  # Pillow has no round line caps.
                r = width / 2
                draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        elif kind == 'fill':
            draw.polygon([(x * unit, y * unit) for x, y in data], fill=color, outline=color, width=width)
        elif kind == 'arc':
            draw.arc([v * unit for v in data[0]], data[1], data[2], fill=color, width=width)
        else:
            draw.ellipse([v * unit for v in data[0]], outline=color, width=width)
    return image.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=512)
def rounded(width, height, radius, fill=None, outline=None, line=0):
    zoom = 4 if width * height < 200_000 else 2
    image = Image.new('RGBA', (width * zoom, height * zoom))
    ImageDraw.Draw(image).rounded_rectangle((0, 0, width * zoom - 1, height * zoom - 1), radius=min(radius, height / 2, width / 2) * zoom,
                                            fill=fill, outline=outline, width=line * zoom)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def photo(widget, key, make):
    """Cache PhotoImages on the Tk root, so they live exactly as long as it does."""
    cache = widget._root().__dict__.setdefault('_editor_photos', {})
    if key not in cache:
        if len(cache) > 1200:
            cache.clear()
        cache[key] = ImageTk.PhotoImage(make(), master=widget)
    return cache[key]


def shape(widget, *args):
    return photo(widget, ('shape', *args), lambda: rounded(*args))


def icon(widget, *args):
    return photo(widget, ('icon', *args), lambda: icon_image(*args))


def dark_title_bar(window):
    """Match the title bar to the window; older Windows versions ignore this."""
    try:
        window.update_idletasks()
        user = ctypes.windll.user32
        user.GetParent.restype = wintypes.HWND
        hwnd = wintypes.HWND(user.GetParent(window.winfo_id()))
        r, g, b = (int(BG[i:i + 2], 16) for i in (1, 3, 5))
        for attribute, value in ((20, 1), (35, r | g << 8 | b << 16)):
            data = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))
    except (OSError, AttributeError):
        pass


class Card(tk.Canvas):
    """Rounded surface; put children in .body."""
    def __init__(self, parent, scale, fill=CARD, radius=12, pad=10, **options):
        super().__init__(parent, bg=parent.cget('bg'), highlightthickness=0, bd=0, width=1, height=1, **options)
        self.fill, self.radius, self.pad = fill, round(radius * scale), round(pad * scale)
        self.outline = None
        self.body = tk.Frame(self, bg=fill)
        self.body.place(x=self.pad, y=self.pad, relwidth=1, relheight=1, width=-2 * self.pad, height=-2 * self.pad)
        self.bind('<Configure>', lambda e: self.paint())

    def paint(self):
        self.delete('all')
        w, h, r = self.winfo_width(), self.winfo_height(), self.radius
        if w < r * 2 or h < r * 2:
            return
        # Corners are pictures and the rest plain rectangles, so resizing is cheap.
        whole = rounded(r * 2 + 2, r * 2 + 2, r, self.fill)
        for i, (x, y) in enumerate(((0, 0), (w - r, 0), (0, h - r), (w - r, h - r))):
            box = ((0, 0, r, r), (r + 2, 0, 2 * r + 2, r), (0, r + 2, r, 2 * r + 2), (r + 2, r + 2, 2 * r + 2, 2 * r + 2))[i]
            self.create_image(x, y, anchor='nw', image=photo(self, ('corner', self.fill, r, i), lambda: whole.crop(box)))
        self.create_rectangle(r, 0, w - r, h, fill=self.fill, outline='')
        self.create_rectangle(0, r, w, h - r, fill=self.fill, outline='')


class Control(tk.Canvas):
    def __init__(self, parent, scale, width, height, **options):
        super().__init__(parent, bg=parent.cget('bg'), highlightthickness=0, bd=0, takefocus=0,
                         width=round(width), height=round(height), **options)
        self.scale_factor = scale
        self.enabled, self.hover, self.pressed = True, False, False
        self.bind('<Configure>', lambda e: self.paint())
        self.bind('<Enter>', lambda e: self.state(hover=True))
        self.bind('<Leave>', lambda e: self.state(hover=False))

    def px(self, value):
        return round(value * self.scale_factor)

    def state(self, **values):
        for name, value in values.items():
            setattr(self, name, value)
        self.paint()

    def size(self):
        return max(2, self.winfo_width()), max(2, self.winfo_height())

    def paint(self):
        raise NotImplementedError


class Button(Control):
    """kind: soft (filled), ghost (filled on hover) or primary."""
    def __init__(self, parent, scale, text='', command=None, icon=None, kind='soft', height=34, tip=None, icon_size=17, round_shape=False):
        self.text, self.command, self.icon, self.kind = text, command, icon, kind
        self.icon_size, self.round_shape = icon_size, round_shape
        self.font = tkfont.Font(parent, family=FONT, size=10)
        super().__init__(parent, scale, 10, height * scale, cursor='hand2')
        self.fit_width()
        self.bind('<ButtonPress-1>', lambda e: self.enabled and self.state(pressed=True))
        self.bind('<ButtonRelease-1>', self.released)
        if tip:
            Tip(self, tip)

    def fit_width(self):
        px = self.px
        if not self.text:
            width = int(self['height'])
        else:
            width = self.font.measure(self.text) + px(26) + (px(self.icon_size + 7) if self.icon else 0)
        self.configure(width=width)

    def released(self, event):
        inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        fire = self.pressed and self.enabled and inside
        self.state(pressed=False)
        if fire and self.command:
            self.command()

    def set(self, enabled=None, text=None, icon=None):
        if enabled is not None and enabled != self.enabled:
            self.enabled = enabled
            self['cursor'] = 'hand2' if enabled else ''
        if text is not None and text != self.text:
            self.text = text
            self.fit_width()
        if icon is not None:
            self.icon = icon
        self.paint()

    def paint(self):
        self.delete('all')
        w, h = self.size()
        active = self.enabled and self.hover
        if self.kind == 'primary':
            fill = RED_SOFT if not self.enabled else RED_HOVER if active and not self.pressed else RED
            color = 'white' if self.enabled else '#94686c'
        else:
            fill = HOVER if active and not self.pressed else RAISED
            if self.kind == 'ghost' and not active:
                fill = None
            color = TEXT if self.enabled else FAINT
        if fill:
            self.create_image(0, 0, anchor='nw', image=shape(self, w, h, h if self.round_shape else self.px(8), fill))
        gap, size = self.px(7), self.px(self.icon_size)
        wide = self.font.measure(self.text) if self.text else 0
        x = (w - wide - (size if self.icon else 0) - (gap if self.icon and self.text else 0)) / 2
        if self.icon:
            nudge = self.px(1) if self.icon == 'play' else 0  # A triangle looks centred slightly right.
            self.create_image(x + size / 2 + nudge, h / 2, image=icon(self, self.icon, size, color))
            x += size + gap
        if self.text:
            self.create_text(x, h / 2, text=self.text, anchor='w', fill=color, font=self.font)


class Chips(Control):
    """One choice out of a few, all visible."""
    def __init__(self, parent, scale, options, value, command, columns=5, row=30):
        self.options, self.value, self.command, self.columns = options, value, command, columns
        self.rows = math.ceil(len(options) / columns)
        self.over = None
        super().__init__(parent, scale, 10, (row * self.rows + 5 * (self.rows - 1)) * scale, cursor='hand2')
        self.bind('<Motion>', lambda e: self.state(over=self.at(e)))
        self.bind('<Leave>', lambda e: self.state(over=None))
        self.bind('<ButtonRelease-1>', self.chosen)

    def cells(self):
        w, h = self.size()
        gap = self.px(5)
        cw, ch = (w - gap * (self.columns - 1)) / self.columns, (h - gap * (self.rows - 1)) / self.rows
        for i in range(len(self.options)):
            x, y = (i % self.columns) * (cw + gap), (i // self.columns) * (ch + gap)
            yield round(x), round(y), round(cw), round(ch)

    def at(self, event):
        return next((i for i, (x, y, w, h) in enumerate(self.cells()) if x <= event.x < x + w and y <= event.y < y + h), None)

    def chosen(self, event):
        index = self.at(event)
        if index is not None and self.options[index][1] != self.value:
            self.state(value=self.options[index][1])
            self.command(self.value)

    def paint(self):
        self.delete('all')
        for i, ((label, value), (x, y, w, h)) in enumerate(zip(self.options, self.cells())):
            on = value == self.value
            fill = RED_SOFT if on else HOVER if i == self.over else RAISED
            self.create_image(x, y, anchor='nw', image=shape(self, max(2, w), max(2, h), self.px(7), fill))
            self.create_text(x + w / 2, y + h / 2, text=label, fill=RED_TEXT if on else TEXT, font=(FONT, 9))


class Slider(Control):
    """command(value) runs while dragging, done() on release."""
    def __init__(self, parent, scale, low, high, value, command, done=None, mark=None, width=10, whole=True):
        self.low, self.high, self.value, self.command, self.done, self.mark, self.whole = low, high, value, command, done, mark, whole
        super().__init__(parent, scale, width * scale, 24 * scale, cursor='hand2')
        self.bind('<ButtonPress-1>', self.move)
        self.bind('<B1-Motion>', self.move)
        self.bind('<ButtonRelease-1>', lambda e: (self.state(pressed=False), self.done and self.done()))

    def move(self, event):
        w, pad = self.winfo_width(), self.px(8)
        value = self.low + max(0, min(1, (event.x - pad) / max(1, w - pad * 2))) * (self.high - self.low)
        if self.mark is not None and abs(value - self.mark) < (self.high - self.low) * 0.02:
            value = self.mark  # Easy to return to the default.
        value = round(value) if self.whole else value
        changed = value != self.value
        self.state(pressed=True, value=value)
        if changed:
            self.command(value)

    def show(self, value):
        if not self.pressed and value != self.value:
            self.state(value=value)

    def paint(self):
        self.delete('all')
        w, h = self.size()
        pad, thick = self.px(8), max(2, self.px(4))
        span = max(4, w - pad * 2)
        part = max(0, min(1, (self.value - self.low) / (self.high - self.low)))
        top = (h - thick) // 2
        self.create_image(pad, top, anchor='nw', image=shape(self, span, thick, thick, HOVER))
        if round(span * part) >= thick:
            self.create_image(pad, top, anchor='nw', image=shape(self, round(span * part), thick, thick, RED))
        if self.mark is not None:
            x = pad + span * (self.mark - self.low) / (self.high - self.low)
            self.create_line(x, h / 2 + self.px(7), x, h / 2 + self.px(10), fill=FAINT, width=max(1, self.px(1.5)))
        knob = self.px(16 if self.hover or self.pressed else 14)
        self.create_image(pad + span * part, h / 2, image=shape(self, knob, knob, knob, '#ffffff'))


class Switch(Control):
    """A labelled on/off row; the whole row is clickable."""
    def __init__(self, parent, scale, text, value, command):
        self.text, self.value, self.command = text, value, command
        super().__init__(parent, scale, 10, 30 * scale, cursor='hand2')
        self.bind('<ButtonRelease-1>', self.toggle)

    def toggle(self, event):
        self.state(value=not self.value)
        self.command(self.value)

    def paint(self):
        self.delete('all')
        w, h = self.size()
        tw, th, gap = self.px(36), self.px(20), self.px(3)
        self.create_text(0, h / 2, text=self.text, anchor='w', fill=TEXT, font=(FONT, 10))
        self.create_image(w - tw, (h - th) // 2, anchor='nw', image=shape(self, tw, th, th, RED if self.value else HOVER))
        knob = th - gap * 2
        self.create_image(w - gap - knob if self.value else w - tw + gap, (h - knob) // 2, anchor='nw',
                          image=shape(self, knob, knob, knob, '#ffffff'))


class Scrollbar(Control):
    """Thin horizontal bar that disappears when everything fits."""
    def __init__(self, parent, scale, command):
        self.command, self.low, self.high, self.grab = command, 0.0, 1.0, 0
        super().__init__(parent, scale, 10, 10 * scale)
        self.bind('<ButtonPress-1>', self.press)
        self.bind('<B1-Motion>', self.drag)
        self.bind('<ButtonRelease-1>', lambda e: self.state(pressed=False))

    def set(self, low, high):
        low, high = float(low), float(high)
        if (low, high) != (self.low, self.high):
            self.state(low=low, high=high)

    def press(self, event):
        w = self.winfo_width()
        self.grab = event.x - self.low * w
        if not self.low * w <= event.x <= self.high * w:
            self.grab = (self.high - self.low) * w / 2
        self.state(pressed=True)
        self.drag(event)

    def drag(self, event):
        self.command('moveto', max(0.0, (event.x - self.grab) / self.winfo_width()))

    def paint(self):
        self.delete('all')
        if self.high - self.low > 0.999:
            return
        w, h = self.size()
        thick = self.px(6)
        length = max(self.px(28), round((self.high - self.low) * w))
        self.create_image(min(self.low * w, w - length), (h - thick) // 2, anchor='nw',
                          image=shape(self, length, thick, thick, FAINT if self.hover or self.pressed else HOVER))


class Progress(Control):
    def __init__(self, parent, scale):
        self.value = 0.0
        super().__init__(parent, scale, 10, 8 * scale)

    def paint(self):
        self.delete('all')
        w, h = self.size()
        self.create_image(0, 0, anchor='nw', image=shape(self, w, h, h, HOVER))
        if round(w * self.value) >= h:
            self.create_image(0, 0, anchor='nw', image=shape(self, round(w * self.value), h, h, RED))


class KeyCap(Control):
    def __init__(self, parent, scale, text):
        self.text = text
        self.font = tkfont.Font(parent, family=FONT, size=8)
        super().__init__(parent, scale, max(self.font.measure(text) + 14 * scale, 24 * scale), 22 * scale)

    def paint(self):
        self.delete('all')
        w, h = self.size()
        self.create_image(0, 0, anchor='nw', image=shape(self, w, h, self.px(5), RAISED))
        self.create_text(w / 2, h / 2, text=self.text, fill=TEXT, font=self.font)


class Tip:
    """Small hover label for buttons without text."""
    def __init__(self, widget, text):
        self.widget, self.text, self.job, self.window = widget, text, None, None
        widget.bind('<Enter>', self.wait, add='+')
        for event in ('<Leave>', '<ButtonPress-1>', '<Destroy>'):
            widget.bind(event, self.hide, add='+')

    def wait(self, event):
        self.hide()
        self.job = self.widget.after(500, self.show)

    def show(self):
        self.job = None
        self.window = window = tk.Toplevel(self.widget)
        window.overrideredirect(True)
        window.attributes('-topmost', True)
        pad = self.widget.px(8)
        tk.Label(window, text=self.text, bg=HOVER, fg=TEXT, font=(FONT, 9), padx=pad, pady=pad // 2).pack()
        window.update_idletasks()
        x = self.widget.winfo_rootx() + (self.widget.winfo_width() - window.winfo_reqwidth()) // 2
        window.geometry(f'+{max(0, x)}+{self.widget.winfo_rooty() + self.widget.winfo_height() + pad // 2}')

    def hide(self, event=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.window:
            self.window.destroy()
            self.window = None
