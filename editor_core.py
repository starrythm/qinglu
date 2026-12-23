"""Clip editing model, media probing, caption rendering and MP4 export.

Every model object is immutable: an edit returns a new Project. Undo is a list
of old references, and worker threads can read a project without locking.
Source files are only ever read.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import datetime as dt
from fractions import Fraction
from functools import lru_cache
import itertools
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import wave

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

CREATE_NO_WINDOW = 0x08000000
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 48000
MIN_LENGTH = 0.1
BATCH = 8
SOUNDS = 24  # Separate sounds mixed by one FFmpeg process.
NEW = -1  # Track of a layer that should get a track of its own.
FOLLOW = '跟随首个片段'
RESOLUTIONS = {'720p': (1280, 720), '1080p': (1920, 1080), '1440p': (2560, 1440), '2160p / 4K': (3840, 2160)}
FRAME_RATES = ('15', '24', '30', '60')
SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0)
_ids = itertools.count(1)


class ExportCancelled(Exception):
    pass


@dataclass(frozen=True)
class Media:
    path: str
    duration: float
    width: int
    height: int
    fps: Fraction
    has_audio: bool
    mono: bool = False

    @property
    def sound_only(self):
        return not self.width


@dataclass(frozen=True)
class Clip:
    media: Media
    start: float
    end: float
    speed: float = 1.0
    volume: int = 100
    muted: bool = False
    crop: tuple | None = None  # x, y, width, height as fractions of the source picture
    gap: float = 0.0           # empty time before the clip; only used on the main track
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def length(self):
        return (self.end - self.start) / self.speed

    def crop_pixels(self):
        w, h = self.media.width, self.media.height
        if not self.crop:
            return 0, 0, w, h
        x, y, cw, ch = self.crop
        pw = max(2, min(w, round(cw * w))) // 2 * 2
        ph = max(2, min(h, round(ch * h))) // 2 * 2
        return min(round(x * w), w - pw), min(round(y * h), h - ph), pw, ph


@dataclass(frozen=True)
class Caption:
    text: str
    start: float
    end: float
    x: float = 0.5   # centre of the caption, as a fraction of the output picture
    y: float = 0.86
    size: float = 6.0  # percent of the output height
    color: str = '#ffffff'
    box: bool = True
    id: int = field(default_factory=lambda: next(_ids))


@dataclass(frozen=True)
class Track:
    kind: str  # 'video' lies over the main track, 'audio' below it
    muted: bool = False
    hidden: bool = False
    id: int = field(default_factory=lambda: next(_ids))


@dataclass(frozen=True)
class Layer:
    """A clip placed freely in time on an extra track."""
    clip: Clip
    at: float
    track: int = 0
    kind: str = 'video'
    x: float = 0.5      # centre and size of the picture, as fractions of the output
    y: float = 0.5
    scale: float = 1.0
    follow: bool = True  # Pictures move with the main track below, sounds with their own picture; music stays.
    id: int = field(default_factory=lambda: next(_ids))

    @property
    def end(self):
        return self.at + self.clip.length

    def source(self, t):
        return self.clip.start + max(0.0, min(t - self.at, self.clip.length)) * self.clip.speed


@dataclass(frozen=True)
class Project:
    clips: tuple = ()     # the main track, in order; see Clip.gap
    captions: tuple = ()
    resolution: str = FOLLOW
    fps: str = FOLLOW
    layers: tuple = ()
    tracks: tuple = ()    # top to bottom
    text_hidden: bool = False

    @property
    def duration(self):
        """The video ends with its last picture, on whichever track that is."""
        return max([self.main_end, *(layer.end for layer in self.layers if layer.kind == 'video')])

    @property
    def main_end(self):
        return sum(c.gap + c.length for c in self.clips)

    @property
    def extent(self):
        """End of the last item, which may lie after the end of the video."""
        return max([self.duration, *(layer.end for layer in self.layers)])

    def layer(self, ident):
        return next((item for item in self.layers if item.id == ident), None)

    def track(self, ident):
        return next((t for t in self.tracks if t.id == ident), None)

    def mates(self, layer):
        return [item for item in self.layers if item.track == layer.track and item.id != layer.id]

    def overlays(self):
        """Visible pictures over the main track, lowest first."""
        for track in reversed(self.tracks):
            if track.kind == 'video' and not track.hidden:
                yield from (item for item in self.layers if item.track == track.id)

    def flattened(self):
        """The project with its track switches applied to the items themselves."""
        muted = {t.id for t in self.tracks if t.muted}
        return replace(self, captions=() if self.text_hidden else self.captions,
                       layers=tuple(replace(item, clip=replace(item.clip, muted=True)) if item.track in muted else item
                                    for item in self.layers))

    def clip(self, ident):
        return next((c for c in self.clips if c.id == ident), None)

    def caption(self, ident):
        return next((c for c in self.captions if c.id == ident), None)

    def index(self, ident):
        return next((i for i, c in enumerate(self.clips) if c.id == ident), None)

    def spans(self):
        """Yield (clip, timeline start, timeline end)."""
        at = 0.0
        for clip in self.clips:
            at += clip.gap
            yield clip, at, at + clip.length
            at += clip.length

    def segments(self):
        """Like spans(), but gapless up to the end of the video: None stands for black."""
        at = 0.0
        for clip, a, b in self.spans():
            if clip.gap:
                yield None, at, a
            yield clip, a, b
            at = b
        if self.duration > at + 1e-6:
            yield None, at, self.duration

    def locate(self, t):
        """Clip and source time on the main track at t, or None where it is empty. The end maps to the last frame."""
        found = None
        for clip, a, b in self.segments():
            found = clip and (clip, clip.start + max(0.0, min(t - a, clip.length)) * clip.speed)
            if t < b - 1e-9:
                break
        return found

    # Edits -----------------------------------------------------------------
    def add(self, medias):
        return replace(self, clips=self.clips + tuple(Clip(m, 0.0, m.duration) for m in medias))

    def with_clips(self, clips):
        """Replace the clips and carry captions along with the picture they sit on."""
        clips = tuple(clips)
        result = replace(self, clips=clips, captions=()).arrange(_follow(self, clips))
        return replace(result, captions=_retime(self, clips, result.duration))

    def with_positions(self, items):
        """Main clips from (clip, start) pairs. Where they would overlap, later ones move right."""
        return self.with_clips(self._spaced(items))

    @staticmethod
    def _spaced(items):
        clips, end = [], 0.0
        for clip, start in sorted(items, key=lambda item: item[1]):
            gap = start - end if start - end > 1e-6 else 0.0
            clips.append(replace(clip, gap=gap))
            end += gap + clip.length
        return tuple(clips)

    def positions(self, without=None):
        return [(clip, a) for clip, a, _ in self.spans() if clip.id != without]

    def fits(self, start, length, ident=None):
        """Whether the main track is free there, apart from the clip `ident` itself."""
        return all(clip.id == ident or b <= start + 1e-6 or a >= start + length - 1e-6 for clip, a, b in self.spans())

    def insert_clip(self, clip, index, after=False):
        """Put a clip in front of the one at `index`; everything after it moves right.

        Empty time at that place stays before the new clip, or behind it with `after`.
        """
        rest = list(self.clips)
        index, gap = max(0, min(index, len(rest))), 0.0
        if index < len(rest) and not after:
            gap, rest[index] = rest[index].gap, replace(rest[index], gap=0.0)
        return self.with_clips((*rest[:index], replace(clip, gap=gap), *rest[index:]))

    def gap(self, ident):
        """The clip, if there is empty time in front of it."""
        clip = self.clip(ident)
        return clip if clip and clip.gap else None

    def close_gap(self, ident):
        """Remove the empty time before a clip."""
        end = next(a for clip, a in self.positions() if clip.id == ident)
        return self.cut_time(end - self.clip(ident).gap, end)

    def cut_time(self, begin, end):
        """Remove a stretch in which the main track is empty; everything after it moves up.

        Captions inside it go. So does the sound of the main track, or the rest would run out of step.
        """
        def moved(t):
            return t if t <= begin else max(begin, t - (end - begin))

        def layers():
            for item in self.layers:
                picture = self.picture_of(item) if item.kind == 'audio' else None
                if not item.follow or (picture and self.clip(picture[0].id) is None):
                    yield item  # Music, or the sound of an overlay.
                elif item.kind == 'video' or item.end <= begin or item.at >= end:
                    yield replace(item, at=moved(item.at))
                else:
                    if begin - item.at >= MIN_LENGTH:
                        yield replace(item, clip=replace(item.clip, end=item.source(begin)))
                    if item.end - end >= MIN_LENGTH:
                        yield replace(item, clip=replace(item.clip, start=item.source(end), id=next(_ids)), at=begin, id=next(_ids))
        after = next((clip.id for clip, a in self.positions() if a >= end - 1e-6), None)
        captions = (replace(c, start=moved(c.start), end=moved(c.end)) for c in self.captions)
        result = replace(self, clips=tuple(replace(c, gap=max(0.0, c.gap - (end - begin))) if c.id == after else c for c in self.clips),
                         captions=tuple(c for c in captions if c.end - c.start >= MIN_LENGTH))
        return result.arrange(layers()).sync_sound(self)

    def split(self, t):
        """Cut the clip under t in two. Returns self when the cut is too close to an edge."""
        for i, (clip, a, b) in enumerate(self.spans()):
            if a < t < b:
                cut = clip.start + (t - a) * clip.speed
                if min(cut - clip.start, clip.end - cut) < MIN_LENGTH:
                    return self
                right = replace(clip, start=cut, gap=0.0, id=next(_ids))
                # Total timing is unchanged, so captions stay where they are.
                return replace(self, clips=self.clips[:i] + (replace(clip, end=cut), right) + self.clips[i + 1:])
        return self

    def remove_clip(self, ident):
        """Take a clip out and move everything after it up."""
        return self.with_clips(self._without(ident))

    def _without(self, ident):
        clips, carried = [], 0.0
        for clip in self.clips:
            if clip.id == ident:
                carried = clip.gap
            else:
                clips.append(replace(clip, gap=clip.gap + carried))
                carried = 0.0
        return clips

    def clear_clip(self, ident):
        """Take a clip out and leave its place empty. Nothing else moves."""
        clips, carried = [], 0.0
        for clip in self.clips:
            if clip.id == ident:
                carried = clip.gap + clip.length
            else:
                clips.append(replace(clip, gap=clip.gap + carried))
                carried = 0.0
        return replace(self, clips=tuple(clips)).arrange(self.layers)

    def move_clip(self, ident, index, after=False):
        """Reorder: the clip ends up at the given index and its old place closes."""
        rest = replace(self, clips=tuple(self._without(ident))).insert_clip(self.clip(ident), index, after)
        return self.with_clips(rest.clips)  # Compared with the original, so captions and layers follow.

    def place_clip(self, ident, start):
        """Move a clip to a free place on the main track and leave its old place empty."""
        return self.with_positions([*self.positions(ident), (self.clip(ident), max(0.0, start))])

    def trim_edge(self, ident, start=None, end=None):
        """Trim up to the neighbours. Unlike trim(), no other clip moves."""
        spans = list(self.spans())
        i = self.index(ident)
        clip, at, stop = spans[i]
        if start is not None:
            low = spans[i - 1][2] if i else 0.0
            start = max(0.0, clip.start - (at - low) * clip.speed, min(start, clip.end - MIN_LENGTH))
            at += (start - clip.start) / clip.speed
            clip = replace(clip, start=start)
        if end is not None:
            high = spans[i + 1][1] if i + 1 < len(spans) else math.inf
            clip = replace(clip, end=min(clip.media.duration, clip.start + (high - at) * clip.speed, max(end, clip.start + MIN_LENGTH)))
        return replace(self, clips=self._spaced([*self.positions(ident), (clip, at)])).arrange(self.layers)

    def trim(self, ident, start=None, end=None):
        """Trim a clip; everything after it moves along."""
        clip = self.clip(ident)
        if start is not None:
            clip = replace(clip, start=max(0.0, min(start, clip.end - MIN_LENGTH)))
        if end is not None:
            clip = replace(clip, end=min(clip.media.duration, max(end, clip.start + MIN_LENGTH)))
        return self.with_clips(clip if c.id == ident else c for c in self.clips)

    def set_clip(self, ident, **changes):
        return self.with_clips(replace(c, **changes) if ident in (None, c.id) else c for c in self.clips)

    def add_caption(self, text, t, length=3.0):
        length = min(length, self.duration)
        start = max(0.0, min(t, self.duration - length))
        caption = Caption(text, start, start + length)
        return replace(self, captions=self.captions + (caption,)), caption.id

    def set_caption(self, ident, **changes):
        return replace(self, captions=tuple(replace(c, **changes) if c.id == ident else c for c in self.captions))

    def split_caption(self, ident, t):
        cap = self.caption(ident)
        if min(t - cap.start, cap.end - t) < MIN_LENGTH:
            return self
        return replace(self.set_caption(ident, end=t), captions=(*self.set_caption(ident, end=t).captions,
                                                                 replace(cap, start=t, id=next(_ids))))

    def remove_caption(self, ident):
        return replace(self, captions=tuple(c for c in self.captions if c.id != ident))

    # Layers ----------------------------------------------------------------
    def arrange(self, layers, moved=None):
        """Adopt these layers. One that overlaps another changes track; `moved` gives way first."""
        tracks, placed = list(self.tracks), []
        for layer in sorted(layers, key=lambda item: (item.id == moved, item.at)):
            choices = [] if layer.track == NEW else sorted((t for t in tracks if t.kind == layer.kind),
                                                           key=lambda t: t.id != layer.track)
            track = next((t for t in choices if all(o.track != t.id or o.end <= layer.at + 1e-6 or o.at >= layer.end - 1e-6
                                                    for o in placed)), None)
            if not track:
                track = Track(layer.kind)
                tracks.insert(0 if layer.kind == 'video' else len(tracks), track)
            placed.append(replace(layer, track=track.id))
        used = {item.track for item in placed}
        result = replace(self, layers=tuple(sorted(placed, key=lambda item: item.id)), tracks=tuple(t for t in tracks if t.id in used))
        total = result.duration
        if any(c.end > total + 1e-9 for c in self.captions):  # The video became shorter.
            result = replace(result, captions=tuple(replace(c, end=min(c.end, total)) for c in self.captions if c.start <= total - MIN_LENGTH))
        return result

    def add_layer(self, media, t, kind):
        """Place a whole file at t, cut to the length of the video."""
        if self.duration and t > self.duration - 0.5:
            t = 0.0
        room = self.duration - t if self.duration else media.duration
        layer = Layer(Clip(media, 0.0, max(MIN_LENGTH, min(media.duration, room))), t, kind=kind, follow=kind == 'video')
        return self.arrange((*self.layers, layer), layer.id), layer.id

    def remove_layer(self, ident):
        return self.arrange(item for item in self.layers if item.id != ident)

    def set_layer(self, ident, **changes):
        return self.arrange((replace(item, **changes) if item.id == ident else item for item in self.layers), ident)

    def set_track(self, ident, **changes):
        return replace(self, tracks=tuple(replace(t, **changes) if t.id == ident else t for t in self.tracks))

    def trim_layer(self, ident, start=None, end=None):
        """Trim up to the neighbours. The other end stays where it is."""
        layer = self.layer(ident)
        clip, at = layer.clip, layer.at
        if start is not None:
            low = max((o.end for o in self.mates(layer) if o.end <= at + 1e-6), default=0.0)
            start = max(0.0, clip.start - (at - low) * clip.speed, min(start, clip.end - MIN_LENGTH))
            at = max(0.0, at + (start - clip.start) / clip.speed)
            clip = replace(clip, start=start)
        if end is not None:
            high = min((o.at for o in self.mates(layer) if o.at >= layer.end - 1e-6), default=math.inf)
            clip = replace(clip, end=min(clip.media.duration, clip.start + (high - at) * clip.speed, max(end, clip.start + MIN_LENGTH)))
        return self.set_layer(ident, clip=clip, at=at)

    def split_layer(self, ident, t):
        layer = self.layer(ident)
        cut = layer.source(t)
        if min(cut - layer.clip.start, layer.clip.end - cut) < MIN_LENGTH:
            return self
        right = replace(layer, clip=replace(layer.clip, start=cut, id=next(_ids)), at=t, id=next(_ids))
        return self.set_layer(ident, clip=replace(layer.clip, end=cut)).arrange_with(right)

    def arrange_with(self, layer):
        return self.arrange((*self.layers, layer), layer.id)

    def detach_sound(self, ident):
        """Give the sound of a main clip or overlay an item of its own on an audio track."""
        layer = self.layer(ident)
        clip = layer.clip if layer else self.clip(ident)
        at = layer.at if layer else next(a for c, a, _ in self.spans() if c.id == ident)
        sound = Layer(replace(clip, crop=None, muted=False, gap=0.0, id=next(_ids)), at, kind='audio')
        silent = replace(clip, muted=True)
        rest = self.set_layer(ident, clip=silent) if layer else self.set_clip(ident, muted=True)
        return rest.arrange_with(sound), sound.id

    def separate_sound(self):
        """Give every picture that still carries its own sound a separate item for it."""
        project = self
        for ident in [*(c.id for c in self.clips if c.media.has_audio and not c.muted),
                      *(item.id for item in self.layers if item.kind == 'video' and item.clip.media.has_audio and not item.clip.muted)]:
            project = project.detach_sound(ident)[0]
        return project

    def pictures(self):
        return [*self.positions(), *((item.clip, item.at) for item in self.layers if item.kind == 'video')]

    def picture_of(self, sound):
        """(clip, start) of the only picture running in step with a separated sound, or None."""
        clip = sound.clip
        found = [(c, at) for c, at in self.pictures()
                 if c.media.path == clip.media.path and c.speed == clip.speed
                 and abs((at - c.start / c.speed) - (sound.at - clip.start / clip.speed)) < 0.02
                 and at < sound.end - 1e-6 and at + c.length > sound.at + 1e-6]
        return found[0] if len(found) == 1 else None

    def sync_sound(self, old):
        """After an edit: sounds follow their picture when it was moved or changed speed."""
        now, changes = {c.id: (c, at) for c, at in self.pictures()}, {}
        for sound in self.layers:
            before = old.layer(sound.id)
            if sound.kind != 'audio' or not sound.follow or not before or (before.clip, before.at) != (sound.clip, sound.at):
                continue
            picture = old.picture_of(before)
            if not picture or picture[0].id not in now:
                continue
            (was, was_at), (new, at) = picture, now[picture[0].id]
            offset = at - new.start / new.speed
            if new.speed == was.speed and abs(offset - (was_at - was.start / was.speed)) < 1e-6:
                continue
            start = max(sound.clip.start, -offset * new.speed)
            if sound.clip.end - start >= MIN_LENGTH:
                changes[sound.id] = replace(sound, at=max(0.0, offset + start / new.speed),
                                            clip=replace(sound.clip, start=start, speed=new.speed))
        return self.arrange(changes.get(item.id, item) for item in self.layers) if changes else self

    def lift_clip(self, ident, t, track=0):
        """Move a main clip to an overlay track and leave its place empty."""
        layer = Layer(replace(self.clip(ident), gap=0.0), max(0.0, t), track)
        # Added before the clip goes, so the video does not become shorter in between.
        return self.arrange_with(layer).clear_clip(ident), layer.id

    def lower_layer(self, ident, index=None, start=None, after=False):
        """Move an overlay into the main track, in front of a clip or to a free place."""
        clip = self.layer(ident).clip
        rest = self.remove_layer(ident)
        return (rest.insert_clip(clip, index, after) if start is None else rest.with_positions([*rest.positions(), (clip, start)])), clip.id

    # Output ----------------------------------------------------------------
    @property
    def first(self):
        """The clip that sets the automatic size and frame rate."""
        return next(iter(self.clips), None) or next((layer.clip for layer in self.layers if layer.kind == 'video'), None)

    def output_size(self):
        if not self.first:
            return 1280, 720
        _, _, w, h = self.first.crop_pixels()
        if self.resolution in RESOLUTIONS:
            size = RESOLUTIONS[self.resolution]
            return size[::-1] if h > w else size
        return max(2, w // 2 * 2), max(2, h // 2 * 2)

    def output_fps(self):
        if self.fps in FRAME_RATES:
            return Fraction(int(self.fps))
        return min(Fraction(60), self.first.media.fps) if self.first else Fraction(30)

    def frame_plan(self):
        """Frames per segment. Rounding the running total keeps long edits from drifting."""
        fps, plan, done = self.output_fps(), [], 0
        for clip, _, end in self.segments():
            total = max(done + bool(clip), round(end * fps))
            plan.append(total - done)
            done = total
        return plan


def _starts(clips):
    starts, at = {}, 0.0
    for clip in clips:
        at += clip.gap
        starts[clip.id] = clip, at
        at += clip.length
    return starts


def _drift(spans, starts, t):
    """How far something on an empty part of the main track moves: with the calmer of its neighbours.

    An edit further left moves both alike, and moving just one of them should not matter.
    """
    before = next(((clip, b) for clip, _, b in reversed(spans) if b <= t + 1e-6), None)
    after = next(((clip, a) for clip, a, _ in spans if a > t), None)
    moves = [] if before else [0.0]
    if before and before[0].id in starts:
        clip, at = starts[before[0].id]
        moves.append(at + clip.length - before[1])
    if after and after[0].id in starts:
        moves.append(starts[after[0].id][1] - after[1])
    return min(moves, key=abs, default=0.0)


def _retime(old, clips, total):
    starts, spans, result = _starts(clips), list(old.spans()), []
    for cap in old.captions:
        length = cap.end - cap.start
        for clip, a, b in spans:
            if cap.start >= b - 1e-9:
                continue
            if cap.start < a - 1e-9:
                start = cap.start + _drift(spans, starts, cap.start)
                break
            if clip.id in starts:
                new, base = starts[clip.id]
                source = clip.start + max(0.0, cap.start - a) * clip.speed
                start = base + (max(new.start, min(source, new.end)) - new.start) / new.speed
                break
            # The picture below was removed: drop the caption with it, or keep
            # only the part that reaches past it.
            length = cap.end - b
            if length < MIN_LENGTH:
                start = None
                break
            cap = replace(cap, start=b)
        else:
            start = cap.start + _drift(spans, starts, cap.start)
        if start is None or total < MIN_LENGTH:
            continue
        length = min(length, total)
        start = max(0.0, min(start, total - length))
        result.append(replace(cap, start=start, end=start + length))
    return tuple(result)


def _follow(old, clips):
    """Keep layers over the picture they were placed on. Unlike captions they are never dropped."""
    starts, spans = _starts(clips), list(old.spans())
    end = max([0.0, *(at + clip.length for clip, at in starts.values())])
    for layer in old.layers:
        if layer.follow and layer.kind == 'video':
            below = next((i for i, (_, a, b) in enumerate(spans) if a - 1e-9 <= layer.at < b - 1e-9), None)
            if below is None:
                t = layer.at + _drift(spans, starts, layer.at)
            elif spans[below][0].id in starts:
                clip, a, _ = spans[below]
                new, base = starts[clip.id]
                source = clip.start + (layer.at - a) * clip.speed
                t = base + (max(new.start, min(source, new.end)) - new.start) / new.speed
            else:  # The picture below is gone: move up to whatever followed it.
                t = next((starts[c.id][1] for c, _, _ in spans[below:] if c.id in starts), end - layer.clip.length)
            layer = replace(layer, at=max(0.0, t))
        yield layer


# Probing -------------------------------------------------------------------
def _frame_rate(text):
    value = float(text)
    for rate in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001)):
        if abs(value - float(rate)) < 0.006:
            return rate
    if abs(value - round(value)) < 0.05 and round(value):
        return Fraction(round(value))
    return Fraction(text).limit_denominator(1000)


def parse_probe(text, path):
    duration = re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)', text)
    video = next((line for line in re.findall(r'Stream #0:\d+.*?: Video: (.+)', text) if 'attached pic' not in line), None)
    size = video and re.search(r'(?<![\w])(\d{2,5})x(\d{2,5})(?![\w])', video)
    sound = re.search(r'Stream #0:\d+.*?: Audio: (.+)', text)
    if not duration or not (size or sound):
        raise ValueError(f'无法读取：{Path(path).name}')
    hours, minutes, seconds = map(float, duration.groups())
    length = hours * 3600 + minutes * 60 + seconds
    if length < MIN_LENGTH:
        raise ValueError(f'太短，无法剪辑：{Path(path).name}')
    mono = bool(sound and re.search(r', mono\b', sound.group(1)))
    if not size:
        return Media(str(path), length, 0, 0, Fraction(30), True, mono)
    width, height = map(int, size.groups())
    turned = re.search(r'rotation of (-?\d+(?:\.\d+)?) degrees', text)
    if turned and round(abs(float(turned.group(1)))) % 180 == 90:
        width, height = height, width
    rate = re.search(r'([\d.]+) fps', video) or re.search(r'([\d.]+) tbr', video)
    fps = _frame_rate(rate.group(1)) if rate and float(rate.group(1)) else Fraction(30)
    return Media(str(path), length, width, height, fps, bool(sound), mono)


def probe(path):
    result = subprocess.run([FFMPEG, '-hide_banner', '-nostdin', '-i', str(path)], stdin=subprocess.DEVNULL,
                            capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=30)
    return parse_probe(result.stderr.decode('utf-8', errors='replace'), path)


# Captions ------------------------------------------------------------------
@lru_cache(maxsize=32)
def _font(size):
    fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
    for name in ('msyhbd.ttc', 'msyh.ttc', 'simhei.ttf', 'simsun.ttc', 'arial.ttf'):
        try:
            return ImageFont.truetype(str(fonts / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


@lru_cache(maxsize=128)
def _caption_image(text, color, box, size):
    font = _font(size)
    stroke = 0 if box else max(1, round(size * 0.07))
    spacing = round(size * 0.3)
    left, top, right, bottom = ImageDraw.Draw(Image.new('RGBA', (1, 1))).multiline_textbbox(
        (0, 0), text, font=font, spacing=spacing, align='center', stroke_width=stroke)
    pad_x, pad_y = (round(size * 0.45), round(size * 0.28)) if box else (2, 2)
    image = Image.new('RGBA', (int(right - left) + pad_x * 2 + 1, int(bottom - top) + pad_y * 2 + 1))
    draw = ImageDraw.Draw(image)
    if box:
        draw.rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius=round(size * 0.22), fill=(0, 0, 0, 150))
    outline = '#ffffff' if color.lower() in ('#111111', '#000000') else '#000000'
    draw.multiline_text((pad_x - left, pad_y - top), text, font=font, fill=color, spacing=spacing, align='center',
                        stroke_width=stroke, stroke_fill=outline)
    return image


def render_caption(caption, width, height):
    """RGBA picture and its top-left position. Preview and export both use this."""
    image = _caption_image(caption.text, caption.color, caption.box, max(6, round(caption.size * height / 100)))
    return image, round(caption.x * width - image.width / 2), round(caption.y * height - image.height / 2)


def layer_box(layer, width, height):
    """Left, top, width and height of an overlay. Preview and export both use this."""
    _, _, w, h = layer.clip.crop_pixels()
    scale = min(width / w, height / h) * layer.scale
    w, h = (max(2, round(v * scale / 2) * 2) for v in (w, h))
    return round(layer.x * width - w / 2), round(layer.y * height - h / 2), w, h


# FFmpeg commands -------------------------------------------------------------
def tempo_filters(speed):
    """atempo sounds best between 0.5 and 2, so larger changes are chained."""
    filters = []
    while speed > 2.0 + 1e-9:
        filters.append('atempo=2.0')
        speed /= 2.0
    while speed < 0.5 - 1e-9:
        filters.append('atempo=0.5')
        speed /= 0.5
    if abs(speed - 1.0) > 1e-9:
        filters.append(f'atempo={speed:.6f}')
    return filters


def stereo_filters(media):
    """Convert to 48 kHz stereo. Resampling first keeps gaps in the source in sync."""
    # FFmpeg's own mono upmix drops the level by 3 dB, so copy the channel instead.
    pan = ['pan=stereo|c0=c0|c1=c0'] if media.mono else []
    return [f'aresample={RATE}:async=1:first_pts=0', *pan, 'aformat=sample_fmts=s16:channel_layouts=stereo']


def _lead_in(clips):
    """Seconds between each cut and the start of the frame on screen at that moment.

    Seeking straight to the cut would skip that frame, which shows when frame times
    are uneven or when the sound outlasts the picture.
    """
    from editor_player import Readers  # Imported late: the player builds on this module.
    readers, leads = Readers(2), []
    try:
        for clip in clips:
            try:
                reader = readers.get(clip.media.path)
                reader.at(clip.start)
                leads.append(min(clip.start, max(0.0, clip.start - reader.position) + 0.001))
            except RuntimeError:
                leads.append(0.0)
    finally:
        readers.close()
    return leads


def _audio_chain(clip, number, samples, lead=0.0):
    """Filter producing exactly `samples` stereo samples for one clip."""
    if clip.muted or not clip.volume or not clip.media.has_audio:
        return f'anullsrc=r={RATE}:cl=stereo,atrim=end_sample={samples}'
    steps = [f'atrim=start={lead:.6f}', 'asetpts=PTS-STARTPTS', *stereo_filters(clip.media), *tempo_filters(clip.speed)]
    if clip.volume != 100:
        steps.append(f'volume={clip.volume / 100:.3f}')
        if clip.volume > 100:
            steps.append('alimiter=limit=0.95:level=0:latency=1')
    return f'[{number}:a:0]' + ','.join([*steps, 'apad', f'atrim=end_sample={samples}'])


def _joined(project):
    """The same video from as few pieces as possible: cuts with nothing removed need no seam."""
    def continues(a, b):
        return abs(a.end - b.start) < 1e-6 and replace(b, start=a.start, end=a.end, gap=a.gap, id=a.id) == a
    clips, layers = [], {}
    for clip in project.clips:
        if clips and not clip.gap and continues(clips[-1], clip):
            clips[-1] = replace(clips[-1], end=clip.end)
        else:
            clips.append(clip)
    for layer in sorted(project.layers, key=lambda item: item.at):
        pieces = layers.setdefault(layer.track, [])
        last = pieces[-1] if pieces else None
        if last and abs(last.end - layer.at) < 1e-6 and continues(last.clip, layer.clip) \
                and replace(layer, clip=last.clip, at=last.at, id=last.id) == last:
            pieces[-1] = replace(last, clip=replace(last.clip, end=layer.clip.end))
        else:
            pieces.append(layer)
    return replace(project, clips=tuple(clips), layers=tuple(item for pieces in layers.values() for item in pieces))


def _overlay_pieces(project, first, last):
    """(layer, clip, first frame, end frame) for the overlays seen between two output frames."""
    fps = project.output_fps()
    for layer in project.overlays():
        a, b = max(first, round(layer.at * fps)), min(last, round(layer.end * fps))
        if a < b:
            start = min(layer.source(float(a / fps)), layer.clip.end - 0.001)
            yield layer, replace(layer.clip, start=start), a, b


def _picture_input(clip, lead, threads):
    return ['-threads', threads, '-ss', f'{clip.start - lead:.6f}', '-t', f'{clip.end - clip.start + lead + 0.25:.6f}',
            '-i', clip.media.path]


def _picture_chain(clip, lead, fps, frames):
    """Exactly `frames` frames of the clip, cropped, starting at time 0."""
    chain = ['tpad=stop=-1:stop_mode=clone', f'setpts=(PTS-{lead:.6f}/TB)/{clip.speed:.6f}', f'fps={fps}:start_time=0',
             f'trim=end_frame={frames}']
    if clip.crop:
        x, y, w, h = clip.crop_pixels()
        chain.append(f'crop={w}:{h}:{x}:{y}')
    return chain


def _batch_command(project, parts, leads, start_frame, start_sample, video, audio, work):
    """Render neighbouring clips and their captions to H.264 plus an exact-length WAV."""
    clips = [clip for clip, _ in parts if clip]
    width, height = project.output_size()
    fps = project.output_fps()
    # Every codec thread holds full frames. By default FFmpeg starts more than one per core,
    # which takes gigabytes for a 4K screen, so the threads are limited and shared.
    cores = min(8, os.cpu_count() or 4)
    pieces = list(_overlay_pieces(project, start_frame, start_frame + sum(frames for _, frames in parts)))
    threads = str(max(1, cores // max(1, len(clips) + len(pieces))))
    inputs, graph, done, sound = [], [], start_frame, start_sample
    leads = [*leads, *_lead_in([clip for _, clip, _, _ in pieces])]
    waiting = iter(leads)
    for i, (clip, frames) in enumerate(parts):
        done += frames
        end = round(done / fps * RATE)
        if not clip:
            graph.append(f'color=black:s={width}x{height}:r={fps},trim=end_frame={frames},setsar=1,format=yuv420p[c{i}]')
            graph.append(f'anullsrc=r={RATE}:cl=stereo,atrim=end_sample={end - sound}[s{i}]')
            sound = end
            continue
        lead, number = next(waiting), inputs.count('-i')
        inputs += _picture_input(clip, lead, threads)
        chain = _picture_chain(clip, lead, fps, frames)
        chain += [f'scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2',
                  f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2', 'setsar=1', 'format=yuv420p']
        graph.append(f'[{number}:v:0]' + ','.join(chain) + f'[c{i}]')
        graph.append(_audio_chain(clip, number, end - sound, lead) + f'[s{i}]')
        sound = end
    count = len(parts)
    graph.append(''.join(f'[c{i}]' for i in range(count)) + f'concat=n={count}:v=1:a=0[v0]')
    graph.append(''.join(f'[s{i}]' for i in range(count)) + f'concat=n={count}:v=0:a=1[a]')
    label, begin, length = 'v0', start_frame / fps, (done - start_frame) / fps
    half = 0.5 / float(fps)  # Switch layers and captions between frames, not on one.
    for number, ((layer, clip, a, b), lead) in enumerate(zip(pieces, waiting)):
        left, top, w, h = layer_box(layer, width, height)
        offset, stop = float((a - start_frame) / fps), float((b - start_frame) / fps)
        chain = [*_picture_chain(clip, lead, fps, b - a), f'scale={w}:{h}', 'setsar=1', 'format=yuv420p', 'settb=AVTB',
                 f'setpts=PTS+({offset - half / 2:.6f})/TB']
        graph.append(f"[{inputs.count('-i')}:v:0]" + ','.join(chain) + f'[o{number}]')
        graph.append(f"[{label}][o{number}]overlay={left}:{top}:enable='gte(t,{offset - half:.6f})*lt(t,{stop - half:.6f})'[p{number}]")
        inputs += _picture_input(clip, lead, threads)
        label = f'p{number}'
    for number, cap in enumerate(project.captions, 1):
        a, b = float(cap.start - begin), float(cap.end - begin)
        if b <= 0 or a >= length or not cap.text.strip():
            continue
        image, left, top = render_caption(cap, width, height)
        picture = work / f'caption_{cap.id}.png'
        if not picture.exists():
            image.save(picture)
        graph.append(f"[{label}][{inputs.count('-i')}:v]overlay={left}:{top}:"
                     f"enable='gte(t,{a - half:.6f})*lt(t,{b - half:.6f})'[v{number}]")
        inputs += ['-i', str(picture)]
        label = f'v{number}'
    script = work / 'graph.txt'  # A file avoids the Windows command-line length limit.
    script.write_text(';\n'.join(graph), encoding='utf-8')
    return [*inputs, '-/filter_complex', str(script),
            '-map', f'[{label}]', '-c:v', 'libx264', '-threads', str(cores), '-preset', 'veryfast', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-g', str(max(1, round(fps * 2))), '-r', str(fps), '-video_track_timescale', '90000',
            '-frames:v', str(done - start_frame), '-map_metadata', '-1', str(video),
            '-map', '[a]', '-c:a', 'pcm_s16le', '-ar', str(RATE), '-ac', '2', '-map_metadata', '-1', str(audio)], done, sound


def _mix_arguments(project, layers, main, last):
    """Inputs and filter adding the sound of these layers to a sound (input number `main`)."""
    inputs, graph, names = [], [], []
    for number, layer in enumerate(layers, main + 1):
        length = min(layer.end, project.duration) - layer.at
        clip = replace(layer.clip, end=layer.clip.start + length * layer.clip.speed)
        inputs += ['-ss', f'{clip.start:.6f}', '-t', f'{clip.end - clip.start + 0.25:.6f}', '-i', clip.media.path]
        graph.append(_audio_chain(clip, number, max(1, round(length * RATE))) + f',adelay={round(layer.at * RATE)}S:all=1[l{number}]')
        names.append(f'[l{number}]')
    graph.append(f'[{main}:a]' + ''.join(names) + f'amix=inputs={len(names) + 1}:duration=first:normalize=0'
                 + (',alimiter=limit=0.97:level=0:latency=1[a]' if last else '[a]'))
    return inputs, ';\n'.join(graph)


def _run(args, log, cancel, on_frame=None):
    with open(log, 'wb') as errors:
        proc = subprocess.Popen([FFMPEG, '-hide_banner', '-nostdin', '-y', '-progress', 'pipe:1', '-nostats', *args],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                                creationflags=CREATE_NO_WINDOW)
        finished = threading.Event()

        def watch():
            while not finished.wait(0.1):
                if cancel.is_set():
                    proc.kill()
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            for line in proc.stdout:
                if on_frame and line.startswith(b'frame='):
                    on_frame(int(line[6:].strip() or 0))
            proc.wait()
        finally:
            finished.set()
            watcher.join()
            proc.stdout.close()
    if cancel.is_set():
        raise ExportCancelled()
    if proc.returncode:
        raise RuntimeError(Path(log).read_text(encoding='utf-8', errors='replace')[-1800:])


def export(project, destination, progress=lambda value: None, cancel=None):
    """Write the edited MP4. The destination only appears once it is complete."""
    destination = Path(destination)
    cancel = cancel or threading.Event()
    if not project.duration:
        raise ValueError('时间轴上还没有视频。')
    project = _joined(project.flattened())
    used = [*project.clips, *(layer.clip for layer in project.layers)]
    for clip in used:
        source = Path(clip.media.path)
        if not source.is_file():
            raise ValueError(f'找不到原文件：{source}')
        if destination.exists() and os.path.samefile(source, destination):
            raise ValueError('不能覆盖正在剪辑的原文件，请换一个文件名。')
    destination.parent.mkdir(parents=True, exist_ok=True)
    work = destination.parent / f'.剪辑缓存_{dt.datetime.now():%Y%m%d_%H%M%S_%f}'
    work.mkdir()
    helper = ThreadPoolExecutor(1)
    try:
        fps = project.output_fps()
        parts = [(clip, frames) for (clip, _, _), frames in zip(project.segments(), project.frame_plan()) if frames]
        total, done, sound_done, names = sum(frames for _, frames in parts), 0, 0, []
        with wave.open(str(work / 'audio.wav'), 'wb') as joined:
            joined.setnchannels(2)
            joined.setsampwidth(2)
            joined.setframerate(RATE)
            # Starting FFmpeg can take seconds on machines that scan it every time,
            # so clips are rendered several per process.
            largest = max(c.media.width * c.media.height for c in used)
            batch = max(2, min(BATCH, 24_000_000 // largest))  # Fewer at a time for 4K sources.
            groups = [parts[first:first + batch] for first in range(0, len(parts), batch)]
            # Looked up ahead of time, while FFmpeg is busy with the pieces before.
            ahead = [helper.submit(_lead_in, [clip for clip, _ in group if clip]) for group in groups]
            for first, (group, leads) in enumerate(zip(groups, ahead)):
                video, audio = work / f'part{first}.mp4', work / 'part.wav'
                args, end, sound_done = _batch_command(project, group, leads.result(), done, sound_done,
                                                       video, audio, work)
                _run(args, work / 'export.log', cancel, lambda n: progress(0.97 * min(done + n, end) / total))
                with wave.open(str(audio), 'rb') as part:
                    while chunk := part.readframes(RATE * 10):
                        joined.writeframesraw(chunk)
                names.append(f"file '{video.name}'\nduration {float((end - done) / fps):.9f}\n")
                done = end
        (work / 'concat.txt').write_text(''.join(names), encoding='utf-8')
        pending = work / 'final.mp4'
        layers = [item for item in project.layers if item.at < project.duration - 1e-6 and not item.clip.muted
                  and item.clip.volume and item.clip.media.has_audio]
        script, heard = work / 'mix.txt', work / 'audio.wav'
        while len(layers) > SOUNDS:  # Windows limits the length of a command line.
            inputs, mix = _mix_arguments(project, layers[:SOUNDS], 0, False)
            script.write_text(mix, encoding='utf-8')
            mixed = work / f'mix{len(layers)}.wav'
            # Floating point, so adding up cannot clip before the limiter at the end.
            _run(['-i', str(heard), *inputs, '-/filter_complex', str(script), '-map', '[a]', '-c:a', 'pcm_f32le', str(mixed)],
                 work / 'export.log', cancel)
            layers, heard = layers[SOUNDS:], mixed
        inputs, sound = [], ['-map', '1:a']
        if layers:
            inputs, mix = _mix_arguments(project, layers, 1, True)
            script.write_text(mix, encoding='utf-8')
            sound = ['-/filter_complex', str(script), '-map', '[a]']
        _run(['-f', 'concat', '-safe', '0', '-i', str(work / 'concat.txt'), '-i', str(heard), *inputs,
              '-map', '0:v', *sound, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
              '-movflags', '+faststart', str(pending)], work / 'export.log', cancel)
        try:
            pending.replace(destination)
        except PermissionError:
            raise RuntimeError(f'无法写入 {destination.name}。它可能正在被其他程序使用，请关闭后重试，或换一个文件名。') from None
        progress(1.0)
        return destination
    finally:
        helper.shutdown(cancel_futures=True)
        # Holds only intermediates made by this export.
        shutil.rmtree(work, ignore_errors=True)
