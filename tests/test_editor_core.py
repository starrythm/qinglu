import subprocess
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

import editor_core as core
import editor_player as player
from editor_core import Caption, Clip, Media, Project
from editor_player import Reader, compose


def media(duration=10.0, width=640, height=360, fps=30, audio=True, path='a.mp4'):
    return Media(path, duration, width, height, Fraction(fps), audio)


def project(*lengths):
    return Project().add(media(n) for n in lengths)


class ModelTests(unittest.TestCase):
    def test_split_keeps_duration_and_source_continuity(self):
        p = project(10, 5).split(4)
        self.assertEqual([(c.start, c.end) for c in p.clips], [(0, 4), (4, 10), (0, 5)])
        self.assertEqual(p.duration, 15)
        self.assertEqual(len({c.id for c in p.clips}), 3)

    def test_split_respects_speed(self):
        p = project(10)
        p = p.set_clip(p.clips[0].id, speed=2.0).split(2)
        self.assertEqual([(c.start, c.end) for c in p.clips], [(0, 4), (4, 10)])

    def test_split_at_edges_does_nothing(self):
        p = project(10, 5)
        for t in (0, 0.05, 10, 9.95, 15, 99):
            self.assertIs(p.split(t), p)

    def test_trim_is_clamped_to_source(self):
        p = project(10)
        ident = p.clips[0].id
        self.assertEqual(p.trim(ident, start=-3, end=50).clips[0].end, 10)
        self.assertAlmostEqual(p.trim(ident, start=20).clips[0].length, core.MIN_LENGTH)

    def test_move_and_remove(self):
        p = project(1, 2, 3)
        first = p.clips[0].id
        self.assertEqual([c.end for c in p.move_clip(first, 2).clips], [2, 3, 1])
        self.assertEqual([c.end for c in p.remove_clip(first).clips], [2, 3])

    def test_locate_end_is_last_clip(self):
        p = project(1, 2)
        self.assertEqual(p.locate(0.5)[1], 0.5)
        self.assertIs(p.locate(1.0)[0], p.clips[1])
        self.assertEqual(p.locate(3.0)[1], 2)
        self.assertIsNone(Project().locate(0))

    def test_captions_follow_their_picture(self):
        p = project(10, 10)
        p, ident = p.add_caption('文字', 12, 2)
        a, b = p.clips
        self.assertEqual(p.remove_clip(a.id).caption(ident).start, 2)
        self.assertEqual(p.move_clip(b.id, 0).caption(ident).start, 2)
        self.assertEqual(p.trim(a.id, end=6).caption(ident).start, 8)
        self.assertEqual(p.set_clip(b.id, speed=2.0).caption(ident).start, 11)
        self.assertIsNone(p.remove_clip(b.id).caption(ident))

    def test_caption_spanning_removed_clip_keeps_remainder(self):
        p = project(5, 5)
        p, ident = p.add_caption('文字', 4, 3)
        left = p.remove_clip(p.clips[0].id).caption(ident)
        self.assertEqual((left.start, left.end), (0, 2))

    def test_frame_plan_does_not_drift(self):
        p = Project(clips=tuple(Clip(media(), 0, 1.01) for _ in range(100)), fps='30')
        self.assertEqual(sum(p.frame_plan()), 3030)

    def test_output_size(self):
        p = project(5)
        self.assertEqual(p.output_size(), (640, 360))
        self.assertEqual(p.set_clip(None, crop=(0.1, 0.1, 0.333, 0.5)).output_size(), (212, 180))
        tall = Project(resolution='1080p').add([media(width=1080, height=2400)])
        self.assertEqual(tall.output_size(), (1080, 1920))

    def test_tempo_chain(self):
        for speed in core.SPEEDS:
            factors = [float(f.split('=')[1]) for f in core.tempo_filters(speed)]
            self.assertAlmostEqual(float(np.prod(factors or [1])), speed)
            self.assertTrue(all(0.5 <= f <= 2 for f in factors))

    def test_parse_probe(self):
        text = '''  Duration: 00:01:02.50, start: 0.000000, bitrate: 100 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], 90 kb/s, 29.97 fps, 29.97 tbr
      Side data:
        displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, stereo'''
        m = core.parse_probe(text, 'x.mp4')
        self.assertEqual((m.duration, m.width, m.height, m.fps, m.has_audio),
                         (62.5, 1080, 1920, Fraction(30000, 1001), True))
        self.assertFalse(m.mono)
        self.assertTrue(core.parse_probe(text.replace('stereo', 'mono, fltp'), 'x.mp4').mono)
        with self.assertRaises(ValueError):
            core.parse_probe('x.txt: Invalid data found', 'x.txt')


    def test_parse_probe_accepts_sound_files(self):
        text = '''  Duration: 00:03:00.00, start: 0.025, bitrate: 192 kb/s
  Stream #0:0: Audio: mp3, 44100 Hz, stereo, fltp, 192 kb/s
  Stream #0:1: Video: mjpeg, yuvj420p, 600x600, 90k tbr (attached pic)'''
        m = core.parse_probe(text, 'x.mp3')
        self.assertTrue(m.sound_only and m.has_audio)
        self.assertEqual(m.duration, 180)


class LayerTests(unittest.TestCase):
    music = media(60, 0, 0, path='m.mp3')

    def kinds(self, p):
        return [t.kind for t in p.tracks]

    def test_sound_is_cut_to_the_video_and_overlaps_get_a_new_track(self):
        p, first = project(10).add_layer(self.music, 2, 'audio')
        self.assertEqual((p.layer(first).at, p.layer(first).end), (2, 10))
        p, second = p.add_layer(self.music, 5, 'audio')
        self.assertEqual(self.kinds(p), ['audio', 'audio'])
        self.assertNotEqual(p.layer(first).track, p.layer(second).track)
        p = p.remove_layer(second)
        self.assertEqual(self.kinds(p), ['audio'])
        self.assertEqual(p.duration, 10)

    def test_moved_layer_gives_way_and_keeps_free_track(self):
        p, a = project(20).add_layer(media(4), 0, 'video')
        p, b = p.add_layer(media(4), 10, 'video')
        track = p.layer(a).track
        self.assertEqual(p.layer(b).track, track)
        moved = p.set_layer(b, at=2)
        self.assertEqual(moved.layer(a).track, track)
        self.assertNotEqual(moved.layer(b).track, track)
        self.assertEqual(moved.tracks[0].id, moved.layer(b).track)  # New pictures go on top.
        self.assertEqual([item.id for item in moved.overlays()], [a, b])
        self.assertEqual(len(p.set_layer(b, track=core.NEW).tracks), 2)

    def test_pictures_follow_the_main_track_and_music_does_not(self):
        p, pip = project(10, 10).add_layer(media(2), 12, 'video')
        p, song = p.add_layer(self.music, 12, 'audio')
        first, second = (c.id for c in p.clips)
        for edited, at in ((p.trim(first, end=6), 8), (p.move_clip(second, 0), 2), (p.set_clip(second, speed=2.0), 11),
                           (p.remove_clip(first), 2), (p.remove_clip(second), 8)):
            self.assertAlmostEqual(edited.layer(pip).at, at)
            self.assertEqual(edited.layer(song).at, 12)

    def test_trim_stops_at_neighbours(self):
        p, a = project(20).add_layer(media(6), 0, 'video')
        p, b = p.add_layer(media(6), 6, 'video')
        p = p.trim_layer(b, start=2)
        self.assertEqual((p.layer(b).at, p.layer(b).end), (8, 12))
        p = p.trim_layer(b, start=-5)
        self.assertEqual((p.layer(b).at, p.layer(b).clip.start), (6, 0))
        p = p.trim_layer(a, end=4).set_layer(a, at=1)
        self.assertEqual(p.trim_layer(a, end=99).layer(a).end, 6)
        self.assertEqual(p.trim_layer(a, start=-9).layer(a).at, 1)

    def test_split_detach_lift_and_lower(self):
        p = project(10, 6)
        p, pip = p.lift_clip(p.clips[1].id, 3)
        self.assertEqual((p.duration, p.layer(pip).at), (10, 3))
        cut = p.split_layer(pip, 5)
        self.assertEqual([(item.at, item.end, item.clip.start) for item in cut.layers], [(3, 5, 0), (5, 9, 2)])
        self.assertEqual(len(cut.tracks), 1)
        back, ident = p.lower_layer(pip, 0)
        self.assertEqual((back.index(ident), back.duration, back.layers, back.tracks), (0, 16, (), ()))
        loud, sound = back.detach_sound(ident)
        self.assertTrue(loud.clip(ident).muted)
        self.assertEqual((loud.layer(sound).at, loud.layer(sound).kind, loud.layer(sound).clip.muted), (0, 'audio', False))

    def test_main_track_can_have_gaps(self):
        p, _ = project(4, 5, 6).add_caption('字', 10, 1)
        a, b, c = (clip.id for clip in p.clips)

        def spans(q):
            return [(clip.id, start, end) for clip, start, end in q.spans()]
        cleared = p.clear_clip(b)
        self.assertEqual(spans(cleared), [(a, 0, 4), (c, 9, 15)])
        self.assertEqual((cleared.duration, cleared.captions), (15, p.captions))
        self.assertIsNone(cleared.locate(6))
        self.assertEqual([(clip and clip.id, x, y) for clip, x, y in cleared.segments()], [(a, 0, 4), (None, 4, 9), (c, 9, 15)])
        closed = cleared.close_gap(c)
        self.assertEqual(spans(closed), [(a, 0, 4), (c, 4, 10)])
        self.assertEqual(closed.captions[0].start, 5)
        far = p.place_clip(c, 20)
        self.assertEqual(spans(far), [(a, 0, 4), (b, 4, 9), (c, 20, 26)])
        self.assertEqual(far.captions[0].start, 21)
        self.assertEqual(spans(far.place_clip(a, 10)), [(b, 4, 9), (a, 10, 14), (c, 20, 26)])
        self.assertTrue(far.fits(9, 11) and not far.fits(8, 3) and far.fits(5, 4, b))
        self.assertEqual(spans(far.remove_clip(b)), [(a, 0, 4), (c, 15, 21)])
        self.assertEqual(spans(p.trim_edge(b, start=1, end=3)), [(a, 0, 4), (b, 5, 7), (c, 9, 15)])
        self.assertEqual(spans(p.trim_edge(b, start=1).trim_edge(b, start=-9, end=99)), [(a, 0, 4), (b, 4, 9), (c, 9, 15)])
        self.assertEqual(spans(p.move_clip(c, 0)), [(c, 0, 6), (a, 6, 10), (b, 10, 15)])
        self.assertEqual(spans(far.move_clip(a, 1, after=True)), [(b, 0, 5), (a, 5, 9), (c, 20, 26)])
        self.assertEqual(spans(far.move_clip(a, 1)), [(b, 0, 5), (a, 16, 20), (c, 20, 26)])

    def test_video_ends_with_the_last_picture(self):
        p = project(4, 5)
        up, pip = p.lift_clip(p.clips[1].id, 4)
        self.assertEqual((up.main_end, up.duration, up.layer(pip).at), (4, 9, 4))
        alone, _ = up.lift_clip(p.clips[0].id, 0)
        self.assertEqual((alone.clips, alone.duration, alone.output_size()), ((), 9, (640, 360)))
        back, ident = up.lower_layer(pip, start=6)
        self.assertEqual([(a, b) for _, a, b in back.spans()], [(0, 4), (6, 11)])
        shorter = up.add_caption('字', 8, 1)[0].remove_layer(pip)
        self.assertEqual((shorter.duration, shorter.captions), (4, ()))

    def test_picture_and_sound_are_cut_separately_but_stay_in_step(self):
        p = project(10, 6).separate_sound()
        (a, b), (sa, sb) = (c.id for c in p.clips), (item.id for item in p.layers)
        self.assertEqual((len(p.tracks), [c.muted for c in p.clips]), (1, [True, True]))

        def sounds(q):
            return sorted((round(s.at, 3), round(s.end, 3), round(s.clip.start, 3)) for s in q.layers if s.kind == 'audio')
        both = [(0, 10, 0), (10, 16, 0)]
        self.assertEqual(sounds(p), both)
        # Each is cut alone.
        cut = p.split(4)
        self.assertEqual((len(cut.clips), sounds(cut)), (3, both))
        self.assertEqual((len(p.split_layer(sa, 4).clips), sounds(p.split_layer(sa, 4))), (2, [(0, 4, 0), (4, 10, 4), (10, 16, 0)]))
        # Moving or changing the speed of a picture takes its sound along.
        self.assertEqual(sounds(p.place_clip(b, 20).sync_sound(p)), [(0, 10, 0), (20, 26, 0)])
        self.assertEqual(sounds(p.move_clip(b, 0).sync_sound(p)), [(0, 6, 0), (6, 16, 0)])
        self.assertEqual(sounds(p.set_clip(a, speed=2.0).sync_sound(p)), [(0, 5, 0), (5, 11, 0)])
        self.assertEqual(sounds(p.lift_clip(b, 12)[0].sync_sound(p)), [(0, 10, 0), (12, 18, 0)])
        # Trimming or clearing a picture, or moving the sound itself, changes nothing else.
        self.assertEqual(sounds(p.trim_edge(a, start=2).sync_sound(p)), both)
        self.assertEqual(sounds(p.clear_clip(a).sync_sound(p)), both)
        self.assertEqual(p.set_layer(sb, at=20).sync_sound(p).layer(sb).at, 20)
        # Closing the hole left by a removed picture cuts the uncut sound as well.
        middle = p.split(3).split(5)
        hole = middle.clear_clip(middle.clips[1].id)
        self.assertEqual(sounds(hole), both)
        self.assertEqual(sounds(hole.close_gap(hole.clips[1].id)), [(0, 3, 0), (3, 8, 5), (8, 14, 0)])

    def test_track_switches(self):
        p, song = project(10).add_layer(self.music, 0, 'audio')
        p, pip = p.add_layer(media(4), 0, 'video')
        p, _ = p.add_caption('文字', 1)
        p = p.set_track(p.layer(song).track, muted=True).set_track(p.layer(pip).track, hidden=True)
        flat = core.replace(p, text_hidden=True).flattened()
        self.assertTrue(flat.layer(song).clip.muted)
        self.assertFalse(flat.layer(pip).clip.muted)
        self.assertEqual((flat.captions, list(flat.overlays())), ((), []))


class ExportTests(unittest.TestCase):
    """Renders small real files, so timing is checked end to end."""
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name) / '剪辑 测试'
        cls.folder.mkdir()
        # One FFmpeg process makes both sources: starting it can be slow.
        # a: brightness encodes the frame number; the tone is silent for the first second.
        # b: left half black, right half white, no sound, another size and rate.
        cls.ramp, cls.split = cls.folder / '源 a.mp4', cls.folder / 'b.mp4'
        encode = ['-pix_fmt', 'yuv420p', '-crf', '4']
        subprocess.run([core.FFMPEG, '-y', '-loglevel', 'error',
                        '-f', 'lavfi', '-i', "color=black:s=320x180:r=30:d=4,format=gray,geq=lum='16+N*1.8'",
                        '-f', 'lavfi', '-i', "aevalsrc='if(gte(t,1),0.4*sin(880*PI*t),0)':d=4:s=48000",
                        '-f', 'lavfi', '-i', 'color=black:s=200x200:r=24:d=2,drawbox=x=100:y=0:w=100:h=200:color=white:t=fill',
                        '-map', '0', '-map', '1', *encode, str(cls.ramp), '-map', '2', *encode, str(cls.split)],
                       check=True, stdin=subprocess.DEVNULL)
        cls.a, cls.b = core.probe(cls.ramp), core.probe(cls.split)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def render(self, p, name):
        """Export, then decode the result; sound comes back mono at 48 kHz."""
        seen = []
        out = core.export(p, self.folder / name, seen.append)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 1.0)
        self.assertFalse(list(self.folder.glob('.剪辑缓存_*')))
        cap, frames = cv2.VideoCapture(str(out), cv2.CAP_FFMPEG), []
        self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), float(p.output_fps()), places=2)
        while (item := cap.read())[0]:
            frames.append(item[1])
        cap.release()
        raw = subprocess.run([core.FFMPEG, '-loglevel', 'error', '-i', str(out), '-f', 's16le', '-ac', '1', '-ar', '48000', '-'],
                             capture_output=True, stdin=subprocess.DEVNULL).stdout
        return frames, np.frombuffer(raw, np.int16).astype(float)

    @staticmethod
    def level(sound):
        """Amplitude of a sine wave from its RMS."""
        return float(np.sqrt(np.mean(sound ** 2) * 2))

    @staticmethod
    def number(frame):
        return round((float(frame.mean()) - 16) / 1.8)

    def test_cut_middle_is_frame_exact(self):
        p = Project().add([self.a]).split(1).split(2)
        p = p.remove_clip(p.clips[1].id)
        frames, sound = self.render(p, 'cut.mp4')
        self.assertEqual(len(frames), 90)
        numbers = [self.number(f) for f in frames]
        expected = [*range(30), *range(60, 120)]
        self.assertLessEqual(max(abs(a - b) for a, b in zip(numbers, expected)), 1)
        self.assertLess(abs(sound[:46000]).max(), 400)
        self.assertGreater(abs(sound[50000:140000]).max(), 9000)
        self.assertAlmostEqual(len(sound) / 48000, 3.0, delta=0.05)

    def test_mixed_sources_speed_crop_volume_and_caption(self):
        self.assertTrue(self.a.has_audio)
        self.assertFalse(self.b.has_audio)
        p = Project(fps='30').add([self.a, self.b])
        first, second = (c.id for c in p.clips)
        p = p.set_clip(first, speed=2.0, volume=50).set_clip(second, crop=(0.5, 0, 0.5, 1))
        p, ident = p.add_caption('测试 Ab', 3, 0.5)
        p = p.set_caption(ident, y=0.5, size=20)
        frames, sound = self.render(p, 'mixed.mp4')
        self.assertEqual(frames[0].shape, (180, 320, 3))
        self.assertEqual(len(frames), 120)
        self.assertAlmostEqual(self.number(frames[30]), 60, delta=2)
        # Half volume, starting at 0.5 s because the clip runs twice as fast.
        self.assertLess(abs(sound[:22000]).max(), 400)
        self.assertAlmostEqual(self.level(sound[40000:90000]), 0.2 * 32767, delta=250)
        self.assertLess(abs(sound[98000:]).max(), 50)
        # Only the white half is left, centred between black bars.
        self.assertGreater(frames[70][90, 160].min(), 230)
        self.assertLess(frames[70][90, 20].max(), 25)
        # Caption is on exactly for frames 90..104, and the preview shows the same picture.
        for n, visible in ((89, False), (90, True), (104, True), (105, False)):
            changed = np.abs(frames[n].astype(int) - frames[70]).max() > 60
            self.assertEqual(changed, visible, n)
        for n in (10, 45, 70, 95):
            clip, source = p.locate(n / 30)
            reader = Reader(clip.media.path)
            preview = np.asarray(compose(p, n / 30, (320, 180), reader.at(source), clip))[:, :, ::-1]
            reader.close()
            self.assertLess(np.abs(preview.astype(int) - frames[n]).mean(), 4, n)

    def test_many_clips_cross_a_batch_boundary(self):
        # 10 slow-motion pieces: more than one FFmpeg batch, with a caption over the seam.
        p = Project(fps='30', clips=tuple(Clip(self.a, i / 5, i / 5 + 0.1, 0.5) for i in range(10)))
        p, ident = p.add_caption('接缝', 1.5, 0.2)
        frames, sound = self.render(p, 'many.mp4')
        self.assertEqual(len(frames), 60)
        self.assertAlmostEqual(len(sound) / 48000, 2.0, delta=0.05)
        for i in range(10):
            self.assertAlmostEqual(self.number(frames[i * 6 + 1][:60]), i * 6, delta=2)
        spread = [float(f[120:].std()) > 5 for f in frames]
        self.assertEqual([i for i, on in enumerate(spread) if on], list(range(45, 51)))

    def test_overlay_is_frame_exact_across_batches(self):
        cap, levels, run = cv2.VideoCapture(str(self.ramp), cv2.CAP_FFMPEG), [], core._run
        while (item := cap.read())[0]:
            levels.append(item[1].mean())
        cap.release()

        def lossless(args, *rest):  # Brightness tells the frame number, so compression must not touch it.
            run(['0' if before == '-crf' else item for before, item in zip([None, *args], args)], *rest)
        for rate in (Fraction(30), Fraction(24), Fraction(30000, 1001)):
            # Ten main clips, so the overlay runs over the seam between two FFmpeg batches.
            p = Project(clips=tuple(Clip(core.replace(self.b, fps=rate), 0, 0.3) for _ in range(10)))
            p, pip = p.add_layer(self.a, 0.5, 'video')
            p = p.set_layer(pip, clip=core.replace(p.layer(pip).clip, start=1.0, end=3.0), x=0.5, y=0.25, scale=0.5)
            p, _ = p.add_caption('上层', 1, 1)
            p = p.set_caption(p.captions[0].id, y=0.28, size=6)
            with patch.object(core, '_run', lossless):
                frames, sound = self.render(p, f'overlay{float(rate):.0f}.mp4')
            self.assertEqual(len(frames), round(3 * rate))
            left, top, w, h = core.layer_box(p.layer(pip), 200, 200)
            self.assertEqual((left, top, w, h), (50, 22, 100, 56))
            first, last = round(0.5 * rate), round(2.5 * rate)
            for n, frame in enumerate(frames):
                box = frame[top + 4:top + 12, left + 4:left + w - 4]
                if first <= n < last:
                    self.assertLess(box.std(), 6, n)
                    expected = 30 + int(max(0, n / rate - Fraction(1, 2)) * 30 + 0.001)
                    # Between unequal rates FFmpeg takes the nearest source frame, which may be the next one.
                    after = levels[expected + (rate != 30)]
                    self.assertTrue(levels[expected] - 0.8 <= box.mean() <= after + 0.8, (rate, n))
                else:
                    self.assertGreater(box.std(), 60, n)
            for n in (first - 1, first + 1, 40, last - 1, last + 1):
                clip, source = p.locate(float(n / rate))
                readers = player.Readers()
                over = [(item, readers.get(item.clip.media.path, 1).at(item.source(float(n / rate)))) for item in p.overlays()
                        if item.at <= n / rate < item.end]
                preview = compose(p, float(n / rate), (200, 200), readers.get(clip.media.path).at(source), clip, over)
                readers.close()
                self.assertLess(np.abs(np.asarray(preview)[:, :, ::-1].astype(int) - frames[n]).mean(), 5, n)
        # The overlay brings its own sound; the tone of its source starts at 1 s, where the overlay begins.
        self.assertLess(abs(sound[:23000]).max(), 100)
        self.assertAlmostEqual(self.level(sound[30000:115000]), 0.4 * 32767, delta=300)
        self.assertLess(abs(sound[122000:]).max(), 100)

    def test_many_separate_sounds(self):
        # More pieces than one FFmpeg process mixes: together they must sound like the uncut source.
        p = Project().add([self.a]).separate_sound()
        for i in range(1, 30):
            last = max(p.layers, key=lambda item: item.at)
            p = p.split_layer(last.id, i / 8)
        self.assertGreater(len(p.layers), core.SOUNDS)
        _, sound = self.render(p, 'pieces.mp4')
        self.assertLess(abs(sound[:46000]).max(), 400)
        self.assertAlmostEqual(self.level(sound[50000:185000]), 0.4 * 32767, delta=250)
        parts = sound[50000:185000].reshape(-1, 1000)
        self.assertLess(np.sqrt((parts ** 2).mean(1) * 2).std(), 250)

    def test_gaps_are_black_and_silent(self):
        # Black 0-0.5, clip 0.5-1, black 1-1.5, clip 1.5-2, then an overlay alone until 2.5.
        clips = Clip(self.a, 2, 2.5, gap=0.5), Clip(self.a, 3, 3.5, gap=0.5)
        p, pip = Project(clips).add_layer(self.a, 0, 'video')
        p = p.set_layer(pip, clip=core.replace(p.layer(pip).clip, start=3.4, end=3.9, muted=True), at=2.0)
        frames, sound = self.render(p, 'gaps.mp4')
        self.assertEqual(len(frames), 75)
        shown = [frame.mean() > 30 for frame in frames]
        self.assertEqual(shown, [False] * 15 + [True] * 15 + [False] * 15 + [True] * 30)
        for n, source in ((15, 60), (29, 74), (45, 90), (59, 104), (61, 103)):
            self.assertAlmostEqual(self.number(frames[n]), source, delta=2)
        for a, b, loud in ((0.05, 0.45, 0), (0.55, 0.95, 0.4), (1.05, 1.45, 0), (1.55, 1.95, 0.4), (2.05, 2.45, 0)):
            self.assertAlmostEqual(self.level(sound[round(a * 48000):round(b * 48000)]) / 32767, loud, delta=0.02)
        worker = player.FrameWorker()
        try:
            for t, bright in ((0.2, False), (0.7, True), (1.2, False), (2.2, True)):
                worker.request(p, t, (320, 180))
                picture, problem = worker.results.get(timeout=20)
                self.assertIsNone(problem)
                self.assertEqual(np.asarray(picture).mean() > 30, bright, t)
        finally:
            worker.close()
            worker.join(5)

    def test_tracks_are_mixed_in_export_and_preview(self):
        song = self.folder / '音乐.mp3'
        subprocess.run([core.FFMPEG, '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', "aevalsrc='0.2*sin(2000*PI*t)':d=9:s=44100",
                        '-c:a', 'libmp3lame', '-b:a', '192k', str(song)], check=True, stdin=subprocess.DEVNULL)
        music = core.probe(song)
        self.assertTrue(music.sound_only)
        p, ident = Project().add([self.a]).add_layer(music, 2, 'audio')
        p = p.set_layer(ident, clip=core.replace(p.layer(ident).clip, start=1, end=5, speed=2.0))
        self.assertEqual((p.layer(ident).at, p.layer(ident).end), (2, 4))
        quiet = p.set_track(p.tracks[0].id, muted=True)
        bank = player.SoundBank()
        try:
            for item in (self.a, music):
                bank.prepare(item)
            deadline = time.monotonic() + 30
            while len(bank.peaks) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            peaks = bank.peaks[self.a.path]
            self.assertAlmostEqual(len(peaks), 4 * player.PEAKS, delta=8)
            self.assertLess(peaks[:90].max(), 0.02)
            self.assertAlmostEqual(float(np.median(peaks[120:380])), 0.4, delta=0.02)

            def tone(sound, hertz, a, b):
                part = sound[round(a * core.RATE):round(b * core.RATE)]
                wave = np.exp(-2j * np.pi * hertz * np.arange(len(part)) / core.RATE)
                return abs(np.mean(part * wave)) * 2 / 32767
            for name, item, loud in (('mix.mp4', p, 0.2), ('quiet.mp4', quiet, 0.0)):
                _, exported = self.render(item, name)
                flat = item.flattened()
                heard = np.concatenate(list(player.mix(player.voices(flat, 0, bank), round(flat.duration * core.RATE))))[:, 0].astype(float)
                self.assertEqual(len(heard), 4 * core.RATE)
                late = np.concatenate(list(player.mix(player.voices(flat, 3, bank), core.RATE)))[:, 0].astype(float)
                self.assertAlmostEqual(tone(late, 1000, 0.1, 0.9), loud, delta=0.012)
                for sound in (exported, heard):
                    self.assertLess(tone(sound, 1000, 1.1, 1.9), 0.003)
                    self.assertAlmostEqual(tone(sound, 1000, 2.1, 3.9), loud, delta=0.012)
                    self.assertAlmostEqual(tone(sound, 440, 1.1, 1.9), 0.4, delta=0.012)
                    self.assertAlmostEqual(tone(sound, 440, 2.1, 3.9), 0.4, delta=0.012)
        finally:
            bank.close()
            bank.join(5)

    def test_source_is_never_overwritten(self):
        p = Project().add([self.a])
        before = self.ramp.read_bytes()
        with self.assertRaises(ValueError):
            core.export(p, self.ramp)
        self.assertEqual(self.ramp.read_bytes(), before)

    def test_cancel_leaves_nothing_behind(self):
        p = Project(resolution='2160p / 4K').add([self.a] * 3)
        cancel = threading.Event()
        with self.assertRaises(core.ExportCancelled):
            core.export(p, self.folder / 'cancelled.mp4', lambda v: cancel.set(), cancel)
        self.assertFalse((self.folder / 'cancelled.mp4').exists())
        self.assertFalse(list(self.folder.glob('.剪辑缓存_*')))

    def test_preview_sound_matches_edit(self):
        bank = player.SoundBank()
        try:
            bank.prepare(self.a)
            deadline = time.monotonic() + 30
            while not bank.ready(self.a) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(bank.ready(self.a))
            for speed in (0.5, 1.0, 2.0, 4.0):
                clip = Clip(self.a, 0, 4, speed, volume=50)
                samples = round(clip.length * core.RATE)
                sound = np.concatenate(list(player.clip_blocks(clip, bank, 0, samples)))[:, 0].astype(float)
                self.assertEqual(len(sound), samples)
                start = round(core.RATE / speed)
                self.assertLess(abs(sound[:start - 2500]).max(), 400)
                tone = sound[start + 2500:-2500]
                self.assertAlmostEqual(self.level(tone), 0.2 * 32767, delta=250)
                # Pitch stays at 440 Hz whatever the speed.
                peak = np.argmax(abs(np.fft.rfft(tone * np.hanning(len(tone))))) * core.RATE / len(tone)
                self.assertAlmostEqual(peak, 440, delta=8)
            folder = bank.folder
        finally:
            bank.close()
        bank.join(5)
        self.assertFalse(folder.exists())


class UnevenTests(unittest.TestCase):
    """A picture that stands still between 1-2 s and ends at 3 s, with 4 s of sound."""
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        source = cls.folder / 'uneven.mp4'
        subprocess.run([core.FFMPEG, '-y', '-loglevel', 'error',
                        '-f', 'lavfi', '-i', "color=black:s=320x180:r=30:d=3,format=gray,geq=lum='16+N*2.3',select='lt(t,1)+gte(t,2)'",
                        '-f', 'lavfi', '-i', "aevalsrc='if(gte(t,1.8),0.4*sin(880*PI*t),0)':d=4:s=48000",
                        '-fps_mode', 'vfr', '-pix_fmt', 'yuv420p', '-crf', '4', str(source)],
                       check=True, stdin=subprocess.DEVNULL)
        cls.source = core.probe(source)
        # Brightness is rounded on the way, so compare with what each source frame really holds.
        cap, cls.levels = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG), {}
        while cap.grab():
            cls.levels[round(cap.get(cv2.CAP_PROP_POS_MSEC) * 0.03)] = float(cap.retrieve()[1].mean())
        cap.release()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def number(self, frame):
        return min(self.levels, key=lambda n: abs(self.levels[n] - frame.mean()))

    @staticmethod
    def expected(t):
        frame = int(t * 30 + 1e-6)
        return 29 if 30 <= frame < 60 else min(frame, 89)

    def test_reader_uses_real_frame_times(self):
        reader = Reader(self.source.path)
        try:
            for t in (0.5, 1.5, 2.5, 3.7, 1.9, 0.0, 2.01, 3.9, 2.99, 1.01):
                self.assertEqual(self.number(reader.at(t)), self.expected(t), t)
        finally:
            reader.close()

    def test_reader_returns_to_the_start_of_a_ts_file(self):
        target = self.folder / 'stream.ts'
        subprocess.run([core.FFMPEG, '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=50:d=2',
                        '-output_ts_offset', '5', '-pix_fmt', 'yuv420p', str(target)], check=True, stdin=subprocess.DEVNULL)
        cap = cv2.VideoCapture(str(target), cv2.CAP_FFMPEG)
        frames = [cap.read()[1] for _ in range(50)]
        cap.release()
        reader = Reader(target)
        try:
            for n in (0, 5, 40, 3, 0, 9):
                self.assertTrue(np.array_equal(reader.at(n / 50), frames[n]), n)
        finally:
            reader.close()

    def test_cut_inside_still_picture_and_after_its_end(self):
        clips = Clip(self.source, 1.5, 2.5), Clip(self.source, 3.4, 4.0)
        out = core.export(Project(clips, fps='30'), self.folder / 'out.mp4')
        cap, numbers = cv2.VideoCapture(str(out), cv2.CAP_FFMPEG), []
        while (item := cap.read())[0]:
            numbers.append(self.number(item[1]))
        cap.release()
        self.assertEqual(numbers, [self.expected(1.5 + i / 30) for i in range(30)] + [89] * 18)
        raw = subprocess.run([core.FFMPEG, '-loglevel', 'error', '-i', str(out), '-f', 's16le', '-ac', '1', '-ar', '48000', '-'],
                             capture_output=True, stdin=subprocess.DEVNULL).stdout
        sound = abs(np.frombuffer(raw, np.int16).astype(float))
        # The tone starts 0.3 s into the first clip, however far back the picture was read.
        self.assertAlmostEqual(np.argmax(sound > 2000) / 48000, 0.3, delta=0.01)

    def test_busy_destination_is_explained(self):
        target = self.folder / 'busy.mp4'
        with open(target, 'wb'):
            with self.assertRaisesRegex(RuntimeError, '其他程序'):
                core.export(Project((Clip(self.source, 0, 0.5),)), target)
        self.assertFalse(list(self.folder.glob('.剪辑缓存_*')))


class DragTests(unittest.TestCase):
    def test_other_edits_end_a_drag_first(self):
        from editor_ui import Editor
        for kind, saved in (('move', False), ('end', True), ('caption_end', True), ('layer_end', True),
                            ('layer_body', False), ('scrub', False)):
            editor = object.__new__(Editor)
            before, shown = project(10), project(8)
            editor.project, editor.last_merge = shown, 'x'
            editor.drag = kind, None if kind == 'scrub' else {'before': before}
            editor.commit, editor.schedule_draw = Mock(), Mock()
            editor.settle()
            self.assertIsNone(editor.drag)
            self.assertEqual(editor.commit.call_args_list, [call(shown)] if saved else [])


if __name__ == '__main__':
    unittest.main()
