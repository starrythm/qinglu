"""Preview frames, thumbnails and audio playback for the clip editor."""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np
from PIL import Image

from editor_core import CREATE_NO_WINDOW, FFMPEG, RATE, layer_box, render_caption, stereo_filters

BLOCK = RATE // 50  # 20 ms
PEAKS = 100          # waveform values per second


class Reader:
    """Finds the frame on screen at a given time, also when frame times are uneven.

    One frame is always grabbed ahead: only the next frame's own time tells how
    long the current one stays visible.
    """
    def __init__(self, path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise RuntimeError('无法解码视频')
        self.step = 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 30)
        self.frame, self.position = None, 0.0
        self.ahead = None  # Time of the grabbed frame, or None at the end of the video.
        self.even = True   # Until frame times prove uneven, frames that will not be shown can be guessed.

    def _grab(self):
        self.ahead = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if self.cap.grab() else None

    def _advance(self):
        ok, frame = self.cap.retrieve()
        if ok:
            self.frame = frame
        self.position = self.ahead
        self._grab()

    def _seek(self, t):
        # Seeking counts in average frames, so it can land late or past the end; then step back.
        for back in (0, 0.5, 2, 8, 30, t):
            target = max(0.0, int((t - back) / self.step) * self.step)
            self.cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
            self._grab()
            if self.ahead is not None and self.ahead <= t:
                break
            if not target:  # Some formats, such as .ts, cannot seek back to their very beginning.
                self.cap.release()
                self.cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
                self._grab()
                break
        if self.ahead is not None:
            self._advance()
            self.position = min(self.position, t)  # The first frame also covers the time before it.

    def at(self, t):
        t = max(0.0, t) + min(self.step * 0.02, 0.001)
        if self.frame is None or t < self.position or (self.ahead is not None and t > self.ahead + 1.0):
            self._seek(t)
        passed = None
        while self.ahead is not None and self.ahead <= t:
            if self.even and t - self.ahead > self.step * 1.5:
                passed = self.ahead  # Another frame should follow in time. Not converting this one saves most of the work.
                self._grab()
            else:
                self._advance()
                passed = None
        if passed is not None:  # It did not: the frame passed over is the one on screen.
            self.even = self.ahead is None
            self._seek(passed + 0.0005)
            while self.ahead is not None and self.ahead <= passed + 0.0005:
                self._advance()
        return self.frame

    def close(self):
        self.cap.release()


class Readers:
    """A few open decoders, owned by one thread."""
    def __init__(self, limit=4):
        self.limit, self.items = limit, OrderedDict()

    def get(self, path, place=0):
        """The same file seen in two places at once needs two decoders, or they would seek all the time."""
        key = path, place
        reader = self.items.pop(key, None) or Reader(path)
        self.items[key] = reader
        while len(self.items) > self.limit:
            self.items.popitem(last=False)[1].close()
        return reader

    def close(self):
        for reader in self.items.values():
            reader.close()
        self.items.clear()


def fit(width, height, box_width, box_height):
    scale = min(box_width / width, box_height / height)
    return max(2, round(width * scale)), max(2, round(height * scale))


def cropped(frame, clip, size=None, box=None):
    """The kept part of a frame, scaled to fit a box or to an exact size."""
    x, y, w, h = clip.crop_pixels()
    real_h, real_w = frame.shape[:2]
    if (real_w, real_h) == (clip.media.width, clip.media.height):
        frame = frame[y:y + h, x:x + w]
    size = size or fit(w, h, *box)
    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if size[0] < w else cv2.INTER_LINEAR)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def compose(project, t, size, frame, clip, overlays=(), run=map):
    """Lay decoded frames out exactly like the exporter does, at preview size. `run` may scale them in parallel."""
    width, height = fit(*project.output_size(), *size)
    boxes = [layer_box(layer, width, height) for layer, _ in overlays]
    jobs = [(over, layer.clip, box[2:]) for (layer, over), box in zip(overlays, boxes)]
    if clip:
        jobs.append((frame, clip, None, (width, height)))
    scaled = list(run(lambda job: cropped(*job), jobs))
    picture = scaled.pop() if clip else Image.new('RGB', (width, height))
    if picture.size != (width, height):
        canvas = Image.new('RGB', (width, height))
        canvas.paste(picture, ((width - picture.width) // 2, (height - picture.height) // 2))
        picture = canvas
    for over, box in zip(scaled, boxes):
        picture.paste(over, box[:2])
    for cap in project.captions:
        if cap.start - 1e-6 <= t < cap.end and cap.text.strip():
            image, left, top = render_caption(cap, width, height)
            picture.paste(image, (left, top), image)
    return picture


class FrameWorker(threading.Thread):
    """Renders the most recently requested preview; stale requests are skipped."""
    def __init__(self):
        super().__init__(daemon=True)
        self.results = queue.Queue(maxsize=2)
        self.condition = threading.Condition()
        self.pending = None
        self.running = True
        self.start()

    def request(self, project, t, size, whole=None):
        """`whole` is the id of a clip or layer to show uncropped and alone."""
        with self.condition:
            self.pending = project, t, size, whole
            self.condition.notify()

    def run(self):
        readers, pool = Readers(6), ThreadPoolExecutor(4)
        while True:
            with self.condition:
                while self.running and self.pending is None:
                    self.condition.wait()
                if not self.running:
                    break
                (project, t, size, whole), self.pending = self.pending, None
            try:
                def frame_of(clip, source, place=0):
                    # Stay inside the clip: its end belongs to the next frame. Every track has its own decoder.
                    return pool.submit(readers.get(clip.media.path, place).at, min(source, clip.end - 0.5 / float(clip.media.fps)))
                over = [] if whole else [(item, frame_of(item.clip, item.source(t), item.track)) for item in project.overlays()
                                         if item.at - 1e-6 <= t < item.end]
                layer = whole and project.layer(whole)
                if layer:
                    clip, source = layer.clip, layer.source(t)
                elif whole and project.clip(whole):
                    clip, a = next((c, a) for c, a in project.positions() if c.id == whole)
                    source = clip.start + max(0.0, min(t - a, clip.length)) * clip.speed
                else:
                    clip, source = project.locate(t) or (None, 0.0)
                frame = clip and frame_of(clip, source, layer.track if layer else 0).result()
                if clip and frame is None:
                    raise RuntimeError('这一帧无法解码')
                if whole and clip:
                    width, height = fit(clip.media.width, clip.media.height, *size)
                    picture = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA),
                                                           cv2.COLOR_BGR2RGB))
                else:
                    over = [(item, future.result()) for item, future in over]
                    picture = compose(project, t, size, frame, clip, [pair for pair in over if pair[1] is not None], pool.map)
                result = picture, None
            except Exception as exc:
                result = None, str(exc)
            while self.running:
                try:
                    self.results.put(result, timeout=0.2)
                    break
                except queue.Full:
                    continue
        pool.shutdown()
        readers.close()

    def close(self):
        with self.condition:
            self.running = False
            self.condition.notify()


class ThumbnailWorker(threading.Thread):
    """Fills in timeline thumbnails, newest request first."""
    def __init__(self, height):
        super().__init__(daemon=True)
        self.height = height
        self.results = queue.Queue()
        self.condition = threading.Condition()
        self.wanted = []
        self.running = True
        self.start()

    def request(self, keys):
        """Replace the wish list with [(path, seconds), ...] still missing on screen."""
        with self.condition:
            self.wanted = list(keys)
            self.condition.notify()

    def run(self):
        readers = Readers(2)
        while True:
            with self.condition:
                while self.running and not self.wanted:
                    self.condition.wait()
                if not self.running:
                    break
                key = self.wanted.pop(0)
            picture = None
            try:
                frame = readers.get(key[0]).at(key[1])
                if frame is not None:
                    h, w = frame.shape[:2]
                    frame = cv2.resize(frame, (max(2, round(w * self.height / h)), self.height), interpolation=cv2.INTER_AREA)
                    picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            except Exception:
                pass  # A missing thumbnail must never interrupt editing.
            self.results.put((key, picture))
        readers.close()

    def close(self):
        with self.condition:
            self.running = False
            self.condition.notify()


def _process_alive(pid):
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
    return bool(handle)


class SoundBank(threading.Thread):
    """Decodes each source's sound once, so playback never has to start FFmpeg."""
    PREFIX = 'qinglu-audio-'

    def __init__(self):
        super().__init__(daemon=True)
        for old in Path(tempfile.gettempdir()).glob(self.PREFIX + '*'):  # Left behind by a crash.
            pid = old.name[len(self.PREFIX):].split('-')[0]
            if pid.isdigit() and int(pid) != os.getpid() and not _process_alive(int(pid)):
                shutil.rmtree(old, ignore_errors=True)
        self.folder = Path(tempfile.mkdtemp(prefix=f'{self.PREFIX}{os.getpid()}-'))
        self.jobs = queue.Queue()
        self.known, self.files, self.peaks = set(), {}, {}
        self.proc = None
        self.running = True
        self.start()

    def prepare(self, media):
        if media.has_audio and media.path not in self.known:
            self.known.add(media.path)
            self.jobs.put(media)

    def ready(self, media):
        return not media.has_audio or media.path in self.files

    def run(self):
        # The first start of the audio system can take over a second; get it
        # out of the way before anyone presses play.
        try:
            import pyaudiowpatch as pa
            with Playback.device_lock:
                pa.PyAudio().terminate()
        except Exception:
            pass
        while (media := self.jobs.get()) is not None and self.running:
            target = self.folder / f'{len(self.files)}.pcm'
            try:
                self.proc = subprocess.Popen(
                    [FFMPEG, '-hide_banner', '-nostdin', '-loglevel', 'error', '-y', '-i', media.path, '-map', '0:a:0',
                     '-af', ','.join(stereo_filters(media)), '-f', 's16le', str(target)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=CREATE_NO_WINDOW)
                if not self.running:
                    self.proc.kill()
                self.proc.wait()
            except OSError:
                pass
            # Record failures too: that source previews silently instead of waiting forever.
            self.files[media.path] = target
            try:
                self.peaks[media.path] = self.measure(target)
            except (OSError, ValueError):
                pass
        shutil.rmtree(self.folder, ignore_errors=True)

    def measure(self, path):
        """Loudness from 0 to 1, PEAKS times per second, for drawing waveforms."""
        step, parts = RATE // PEAKS, []
        with open(path, 'rb') as file:
            while self.running and (data := file.read(step * 4 * PEAKS * 60)):
                block = np.abs(np.frombuffer(data[:len(data) // 4 * 4], np.int16).reshape(-1, 2).astype(np.int32)).max(1)
                parts.append(np.maximum.reduceat(block, np.arange(0, len(block), step)))
        return np.concatenate(parts).astype(np.float32) / 32768 if parts else np.zeros(0, np.float32)

    def close(self):
        self.running = False
        self.jobs.put(None)
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


class Sound:
    """Random access to one decoded source; anything outside it is silence."""
    def __init__(self, path):
        try:
            self.file = open(path, 'rb')
        except OSError:
            self.file = None

    def read(self, start, count):
        block = np.zeros((count, 2), np.float32)
        if self.file and start + count > 0:
            skip = max(0, -start)
            self.file.seek((start + skip) * 4)
            data = self.file.read((count - skip) * 4)
            data = np.frombuffer(data[:len(data) // 4 * 4], np.int16).reshape(-1, 2)
            block[skip:skip + len(data)] = data
        return block

    def close(self):
        if self.file:
            self.file.close()


def stretch(sound, start, speed):
    """Change tempo without changing pitch (WSOLA). Yields 1024-sample blocks."""
    hop, reach = 1024, 512
    fade = (0.5 - 0.5 * np.cos(np.pi * (np.arange(hop) + 0.5) / hop)).astype(np.float32)[:, None]
    tail = sound.read(round(start), hop)
    step = 0
    while True:
        # Pick the nearby piece that best continues the waveform already playing.
        base = round(start + step * hop * speed) - reach
        area = sound.read(base, hop * 2 + reach * 2)
        mono, target = area[::4].sum(1), tail[::4].sum(1)
        n = len(target)
        scores = np.correlate(mono[:n + reach // 2], target, 'valid')
        energy = np.convolve(mono[:n + reach // 2] ** 2, np.ones(n), 'valid')
        best = int(np.argmax(scores / np.sqrt(energy + 1e3))) * 4
        yield tail * (1 - fade) + area[best:best + hop] * fade
        tail = area[best + hop:best + hop * 2]
        step += 1


def clip_blocks(clip, bank, offset, samples):
    """Yield exactly `samples` int16 stereo samples of a clip, starting `offset` seconds in."""
    path = bank.files.get(clip.media.path)
    if clip.muted or not clip.volume or not path:
        for at in range(0, samples, BLOCK):
            yield np.zeros((min(BLOCK, samples - at), 2), np.int16)
        return
    sound, gain = Sound(path), clip.volume / 100
    start = (clip.start + offset * clip.speed) * RATE
    try:
        if clip.speed == 1.0:
            source = (sound.read(round(start) + at, BLOCK) for at in range(0, samples, BLOCK))
        else:
            source = stretch(sound, start, clip.speed)
        while samples > 0:
            block = next(source)[:samples] * gain
            samples -= len(block)
            yield np.clip(block, -32000, 32000).astype(np.int16)
    finally:
        sound.close()


class Voice:
    """One clip in the mix, opened when it is first heard."""
    def __init__(self, clip, bank, start, end, offset):
        self.start, self.end = start, end
        self.blocks = clip_blocks(clip, bank, offset, end - start)
        self.rest = np.zeros((0, 2), np.int16)

    def read(self, count):
        parts, missing = [], count
        while missing > 0:
            if not len(self.rest):
                self.rest = next(self.blocks)
            parts.append(self.rest[:missing])
            self.rest = self.rest[missing:]
            missing -= len(parts[-1])
        return np.concatenate(parts)


def voices(project, begin, bank):
    """Everything audible from `begin` on, timed in samples from there."""
    items = [*project.spans(), *((layer.clip, layer.at, min(layer.end, project.duration)) for layer in project.layers)]
    for clip, a, b in items:
        # Rounding positions, not lengths, keeps many cuts from adding up to drift.
        start, end = max(0, round((a - begin) * RATE)), round((b - begin) * RATE)
        if end > start and not clip.muted and clip.volume and clip.media.has_audio:
            yield Voice(clip, bank, start, end, max(0.0, begin - a))


def mix(playing, total):
    """Yield 20 ms blocks of int16 stereo with all voices added up."""
    playing = list(playing)
    try:
        for at in range(0, total, BLOCK):
            count = min(BLOCK, total - at)
            block = np.zeros((count, 2), np.int32)
            for voice in playing:
                a, b = max(voice.start, at), min(voice.end, at + count)
                if a < b:
                    block[a - at:b - at] += voice.read(b - a)
            yield np.clip(block, -32000, 32000).astype(np.int16)
    finally:
        for voice in playing:
            voice.blocks.close()


class Playback(threading.Thread):
    """Plays the edited sound and serves as the clock for the picture.

    Falls back to the system clock when no output device is available.
    """
    device_lock = threading.Lock()

    def __init__(self, project, start, bank):
        super().__init__(daemon=True)
        self.bank = bank
        self.project, self.begin, self.total = project, start, project.duration
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.anchor = None      # (perf_counter, seconds heard)
        self.written = 0.0
        self.silent = False
        self.last = start
        self.start()

    @property
    def position(self):
        with self.lock:
            if self.anchor is None:
                return self.last
            at, heard = self.anchor
            value = heard + time.perf_counter() - at
            if not self.silent:
                value = min(value, self.written)
            self.last = max(self.last, min(self.total, self.begin + max(0.0, value)))
            return self.last

    @property
    def finished(self):
        return self.position >= self.total - 0.005

    def stop(self):
        self.cancelled.set()

    def run(self):
        audio = stream = None
        try:
            try:
                import pyaudiowpatch as pa
                with self.device_lock:
                    audio = pa.PyAudio()
                    stream = audio.open(format=pa.paInt16, channels=2, rate=RATE, output=True, frames_per_buffer=BLOCK)
                latency = stream.get_output_latency()
            except Exception:
                with self.lock:
                    self.silent, self.anchor = True, (time.perf_counter(), 0.0)
                return
            played = 0
            for block in mix(voices(self.project, self.begin, self.bank), round((self.total - self.begin) * RATE)):
                if self.cancelled.is_set():
                    return
                stream.write(block.tobytes())
                played += len(block)
                with self.lock:
                    self.written = played / RATE
                    self.anchor = time.perf_counter(), self.written - latency
        except Exception:
            # The device vanished mid-play: carry on with the picture only.
            now = self.position
            with self.lock:
                self.silent, self.anchor = True, (time.perf_counter(), now - self.begin)
        finally:
            with self.device_lock:
                try:
                    if stream:
                        stream.close()
                    if audio:
                        audio.terminate()
                except Exception:
                    pass
