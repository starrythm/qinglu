"""Expanding rings where the mouse is clicked while recording: red for left, blue for right.

For the desktop the rings are small click-through windows, so they are captured with it.
A recorded window does not include other windows, so there they are drawn into its frames.
"""
import ctypes
from ctypes import wintypes as W
import functools
import threading
import time
import numpy as np
from PIL import Image, ImageDraw

COLORS = {'left': (250, 93, 97), 'right': (59, 130, 246)}
STEPS = 20
DURATION = 0.5   # Seconds a ring takes to spread and fade.
HOLD = 0.3       # Pressed for longer than this, a small ring follows the pointer.
REACH = 35       # Farthest a ring gets from the pointer, at 100% display scaling.


@functools.lru_cache(maxsize=256)
def ring(button, step, scale):
    """Premultiplied BGRA picture centred on the pointer; `step` None is a held button."""
    size = 2 * round(REACH * scale) + 1
    if step is None:
        radius, alpha, width = 13, 0.95, 3
    else:
        u = step / STEPS
        radius, alpha, width = 8 + 24 * (1 - (1 - u) ** 3), 1 - u, 4 - 2 * u
    mask = Image.new('L', (size * 4, size * 4))
    c, r = size * 2, radius * scale * 4
    ImageDraw.Draw(mask).ellipse((c - r, c - r, c + r, c + r), outline=round(255 * alpha), width=round(width * scale * 4))
    cover = np.asarray(mask.resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint16)
    red, green, blue = COLORS[button]
    return np.dstack([(cover * v + 127) // 255 for v in (blue, green, red, 255)]).astype(np.uint8)


def paint(frame, picture, x, y):
    """Blend a ring into a BGRA frame in place, clipped at its edges."""
    half = picture.shape[0] // 2
    left, top = max(0, x - half), max(0, y - half)
    right, bottom = min(frame.shape[1], x + half + 1), min(frame.shape[0], y + half + 1)
    if left >= right or top >= bottom:
        return
    piece = picture[top - y + half:bottom - y + half, left - x + half:right - x + half].astype(np.uint16)
    area = frame[top:bottom, left:right]
    area[:, :, :3] = (piece[:, :, :3] + (area[:, :, :3] * (255 - piece[:, :, 3:]) + 127) // 255).clip(0, 255)


class Clicks:
    """Turns mouse button states into the rings visible right now."""
    def __init__(self, accept, state=None, position=None, clock=time.monotonic):
        u = ctypes.windll.user32
        # Physical buttons are reported, so left and right may be swapped.
        codes = (2, 1) if u.GetSystemMetrics(23) else (1, 2)
        self.buttons = dict(zip(COLORS, codes))
        self.accept, self.clock = accept, clock
        self.state = state or u.GetAsyncKeyState
        self.position = position or pointer
        self.pressed = {}   # button: (time, whether it is shown)
        self.rings = []
        for code in codes:
            self.state(code)  # Forget presses from before the recording.

    def visible(self):
        """[(button, step or None, x, y)]"""
        now = self.clock()
        x, y = self.position()
        for button, code in self.buttons.items():
            value = self.state(code)
            if value & 0x8000 and button in self.pressed:
                continue
            # The lowest bit reports a click that began and ended since the last look.
            if value & 0x8001:
                shown = bool(self.accept(x, y))
                self.pressed[button] = now, shown
                if shown:
                    self.rings.append((now, button, x, y))
            if not value & 0x8000:
                self.pressed.pop(button, None)
        self.rings = [item for item in self.rings if now - item[0] < DURATION]
        result = [(button, int((now - start) / DURATION * STEPS), a, b) for start, button, a, b in self.rings]
        result += [(button, None, x, y) for button, (start, shown) in self.pressed.items() if shown and now - start >= HOLD]
        return result


def pointer():
    point = W.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
    return point.x, point.y


def window_at(x, y):
    u = ctypes.windll.user32
    u.WindowFromPoint.argtypes = [W.POINT]
    u.WindowFromPoint.restype = W.HWND
    u.GetAncestor.argtypes = [W.HWND, W.UINT]
    u.GetAncestor.restype = W.HWND
    return u.GetAncestor(u.WindowFromPoint(W.POINT(x, y)), 2)


def display_scale():
    try:
        return ctypes.windll.user32.GetDpiForSystem() / 96
    except AttributeError:
        return 1.0


class WindowClicks:
    """Rings for the frames of one recorded window."""
    def __init__(self, hwnd, **source):
        self.hwnd = hwnd
        self.scale = display_scale()
        self.clicks = Clicks(lambda x, y: window_at(x, y) == hwnd, **source)

    def draw(self, frame):
        """The same frame, or a copy with rings: the original is shared with screenshots."""
        rings = self.clicks.visible()
        if not rings:
            return frame
        rect = W.RECT()  # Without the invisible resize border, like the captured frame.
        if ctypes.windll.dwmapi.DwmGetWindowAttribute(W.HWND(self.hwnd), 9, ctypes.byref(rect), ctypes.sizeof(rect)):
            return frame
        frame = frame.copy()
        for button, step, x, y in rings:
            paint(frame, ring(button, step, self.scale), x - rect.left, y - rect.top)
        return frame


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [('size', W.DWORD), ('width', W.LONG), ('height', W.LONG), ('planes', W.WORD), ('bits', W.WORD),
                ('compression', W.DWORD), ('image', W.DWORD), ('xppm', W.LONG), ('yppm', W.LONG), ('used', W.DWORD), ('important', W.DWORD)]


class DesktopRings:
    """Shows the rings on the desktop, inside the recorded area only."""
    WINDOWS = 6

    def __init__(self, rect, **source):
        self.rect, self.source = rect, source
        self.error = None
        self.ready, self.stopped = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.run, name='Click highlight', daemon=True)
        self.thread.start()
        self.ready.wait(3)

    def accept(self, x, y):
        left, top, width, height = self.rect
        if not (left <= x < left + width and top <= y < top + height):
            return False
        # The recording controls are missing from the video, so clicks on them must be too.
        affinity = W.DWORD()
        u = ctypes.windll.user32
        u.GetWindowDisplayAffinity.argtypes = [W.HWND, ctypes.POINTER(W.DWORD)]
        return not (u.GetWindowDisplayAffinity(window_at(x, y), ctypes.byref(affinity)) and affinity.value)

    def run(self):
        # Own library objects: argument types set here cannot disturb other modules.
        u, g = ctypes.WinDLL('user32', use_last_error=True), ctypes.WinDLL('gdi32')
        u.CreateWindowExW.argtypes = [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, *[ctypes.c_int] * 4, W.HWND, W.HMENU, W.HINSTANCE, ctypes.c_void_p]
        u.CreateWindowExW.restype = W.HWND
        u.UpdateLayeredWindow.argtypes = [W.HWND, W.HDC, *[ctypes.c_void_p] * 2, W.HDC, ctypes.c_void_p, W.DWORD, ctypes.c_void_p, W.DWORD]
        u.SetWindowPos.argtypes = [W.HWND, W.HWND, *[ctypes.c_int] * 4, W.UINT]
        u.ShowWindow.argtypes = [W.HWND, ctypes.c_int]
        u.DestroyWindow.argtypes = [W.HWND]
        g.CreateCompatibleDC.argtypes = [W.HDC]
        g.CreateCompatibleDC.restype = W.HDC
        g.CreateDIBSection.argtypes = [W.HDC, ctypes.c_void_p, W.UINT, ctypes.POINTER(ctypes.c_void_p), W.HANDLE, W.DWORD]
        g.CreateDIBSection.restype = W.HBITMAP
        g.SelectObject.argtypes = [W.HDC, W.HANDLE]
        g.SelectObject.restype = W.HANDLE
        g.DeleteObject.argtypes = [W.HANDLE]
        g.DeleteDC.argtypes = [W.HDC]
        windows, dc, bitmap, old = [], None, None, None
        try:
            scale = display_scale()
            size = ring('left', 0, scale).shape[0]
            # Layered, click-through, always on top, never activated, not in the taskbar.
            for _ in range(self.WINDOWS):
                hwnd = u.CreateWindowExW(0x80000 | 0x20 | 0x8 | 0x08000000 | 0x80, 'Static', '', 0x80000000, 0, 0, size, size, None, None, None, None)
                if not hwnd:
                    raise ctypes.WinError(ctypes.get_last_error())
                windows.append(hwnd)
            header = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), size, -size, 1, 32)
            bits = ctypes.c_void_p()
            dc = g.CreateCompatibleDC(None)
            bitmap = g.CreateDIBSection(dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
            if not bitmap:
                raise OSError('CreateDIBSection')
            old = g.SelectObject(dc, bitmap)
            extent, origin, blend = W.SIZE(size, size), W.POINT(0, 0), (ctypes.c_ubyte * 4)(0, 0, 255, 1)
            clicks = Clicks(self.accept, **self.source)
            self.ready.set()
            shown, message = 0, W.MSG()
            while not self.stopped.wait(0.01):
                while u.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
                    u.DispatchMessageW(ctypes.byref(message))
                rings = clicks.visible()[-self.WINDOWS:]
                for hwnd, (button, step, x, y) in zip(windows, rings):
                    ctypes.memmove(bits, ring(button, step, scale).tobytes(), size * size * 4)
                    place = W.POINT(x - size // 2, y - size // 2)
                    u.UpdateLayeredWindow(hwnd, None, ctypes.byref(place), ctypes.byref(extent), dc, ctypes.byref(origin), 0, ctypes.byref(blend), 2)
                for hwnd in windows[shown:len(rings)]:
                    u.SetWindowPos(hwnd, W.HWND(-1), 0, 0, 0, 0, 0x0053)  # Show on top; keep place, size and focus.
                for hwnd in windows[len(rings):shown]:
                    u.ShowWindow(hwnd, 0)
                shown = len(rings)
        except Exception as exc:
            self.error = str(exc)
        finally:
            for hwnd in windows:
                u.DestroyWindow(hwnd)
            if old:
                g.SelectObject(dc, old)
            if bitmap:
                g.DeleteObject(bitmap)
            if dc:
                g.DeleteDC(dc)
            self.ready.set()

    def close(self):
        self.stopped.set()
        self.thread.join(2)
