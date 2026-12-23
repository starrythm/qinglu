"""Clip editor window: preview, timeline, clip and caption settings, export."""
from __future__ import annotations
import datetime as dt
import math
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageTk

import editor_core as core
from editor_core import Project
from editor_player import PEAKS, FrameWorker, Playback, SoundBank, ThumbnailWorker
import editor_widgets as ui
from editor_widgets import FONT, RED
from recorder_ui import ICON

VIDEO = '*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.flv *.wmv *.ts'
AUDIO = '*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus *.wma'
FILE_TYPES = {None: ('导入素材', [('视频和音频', f'{VIDEO} {AUDIO}')]), 'video': ('叠加视频', [('视频文件', VIDEO)]),
              'audio': ('添加音频', [('音频和视频', f'{AUDIO} {VIDEO}')])}
COLORS = ('#ffffff', '#ffd84d', '#fa5d61', '#4da3ff', '#57c785', '#111111')
GREEN = '#62d19a'
DARKEN = [round(v * 0.35) for v in range(256)] * 3
HELP = ((('空格',), '播放或暂停'), (('S',), '分割选中的片段'), (('Delete',), '删除，留下空白'), (('Shift', 'Delete'), '删除并接上后面'), (('Ctrl', 'Z'), '撤销'),
        (('Ctrl', 'Y'), '重做'), (('←', '→'), '前后移动一帧'), (('Ctrl', '滚轮'), '缩放时间轴'))


class Row(NamedTuple):
    """One timeline track on screen. `track` is None for text, the main track and empty tracks."""
    kind: str  # 'text', 'video' (overlay), 'main' or 'audio'
    track: object
    y: int
    height: int


def clock(seconds, precise=True):
    ticks = max(0, round(seconds * 100))
    whole, part = divmod(ticks, 100)
    text = f'{whole // 60:02}:{whole % 60:02}' if whole < 3600 else f'{whole // 3600}:{whole // 60 % 60:02}:{whole % 60:02}'
    return f'{text}.{part:02}' if precise else text


def speed_text(speed):
    return f'{speed:g}x'


class Editor:
    def __init__(self, root, folder, paths=(), on_close=None):
        self.root, self.folder, self.on_close = root, Path(folder), on_close
        self.project = Project()
        self.undo_stack, self.redo_stack, self.last_merge = [], [], None
        self.dirty = False
        self.t = 0.0
        self.selection = None       # ('clip' | 'caption' | 'layer' | 'gap', id); a gap has the id of the clip after it
        self.crop_id = self.crop_box = None
        self.playback = None
        self.shown_frame = None
        self.drag = None
        self.pps = 60.0             # timeline pixels per second
        self.fitted = True          # keep the whole edit in view until the user zooms
        self.thumbs = {}
        self.peak_count = 0
        self.pictures = {}
        self.redraw_job = None
        self.events = queue.Queue()
        self.importing = 0
        self.export_cancel = None
        self.exported = None
        self.closed = False
        self.page = None            # 'export' replaces the settings panel
        self.export_value, self.export_note = 0.0, ''
        self.preview_image = self.preview_picture = None
        self.preview_box = (0, 0, 1, 1)

        self.win = win = tk.Toplevel(root)
        win.title('轻录 · 剪辑')
        win.configure(bg=ui.BG)
        if ICON.exists():
            win.iconbitmap(str(ICON))
        self.scale = win.winfo_fpixels('1i') / 96
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        w, h = min(self.px(1240), round(sw * 0.92)), min(self.px(820), round(sh * 0.9))
        win.geometry(f'{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - self.px(16))}')
        win.minsize(min(w, self.px(900)), min(h, self.px(700)))
        win.bind('<Configure>', lambda e: self.schedule_draw() if e.widget is win else None)
        ui.dark_title_bar(win)
        self.build()
        self.bind_keys()
        win.protocol('WM_DELETE_WINDOW', self.close)

        self.frames = FrameWorker()
        self.thumbnails = ThumbnailWorker(self.clip_h)
        self.sounds = SoundBank()
        self.build_panel()
        self.update_controls()
        self.tick()
        if paths:
            self.import_files(paths)

    # Construction ------------------------------------------------------------
    def px(self, value):
        return round(value * self.scale)

    def icon(self, name, size=18, color=ui.TEXT):
        return ui.icon(self.win, name, self.px(size), color)

    def button(self, parent, text='', command=None, icon=None, kind='soft', **options):
        return ui.Button(parent, self.scale, text, command, icon, kind, **options)

    def label(self, parent, text='', size=10, color=ui.TEXT, **options):
        return tk.Label(parent, text=text, bg=parent.cget('bg'), fg=color, font=(FONT, size), bd=0, padx=0, pady=0, **options)

    def build(self):
        win, px = self.win, self.px
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)
        edge, gap = px(14), px(10)

        top = tk.Frame(win, bg=ui.BG)
        top.grid(row=0, column=0, columnspan=2, sticky='ew', padx=edge, pady=(px(10), gap))
        self.import_button = self.button(top, '导入素材', self.choose_files, 'plus')
        self.import_button.pack(side='left')
        self.undo_button = self.button(top, '', self.undo, 'undo', 'ghost', tip='撤销  Ctrl+Z')
        self.undo_button.pack(side='left', padx=(px(12), 0))
        self.redo_button = self.button(top, '', self.redo, 'redo', 'ghost', tip='重做  Ctrl+Y')
        self.redo_button.pack(side='left', padx=(px(2), 0))
        self.status = self.label(top, '', 9, ui.DIM)
        self.status.pack(side='left', padx=px(14))
        self.export_button = self.button(top, '导出', self.toggle_export_page, 'export', 'primary')
        self.export_button.pack(side='right')

        stage = ui.Card(win, self.scale, ui.STAGE, pad=8)
        stage.grid(row=1, column=0, sticky='nsew', padx=(edge, 0))
        bar = tk.Frame(stage.body, bg=ui.STAGE, height=px(48))
        bar.pack(side='bottom', fill='x')
        self.view = tk.Canvas(stage.body, bg=ui.STAGE, highlightthickness=0, width=1, height=1)
        self.view.pack(fill='both', expand=True)
        self.view.bind('<Configure>', lambda e: self.refresh())
        self.view.bind('<ButtonPress-1>', self.view_press)
        self.view.bind('<B1-Motion>', self.view_drag)
        self.view.bind('<ButtonRelease-1>', self.view_release)
        clocks = tk.Frame(bar, bg=ui.STAGE)
        clocks.place(x=px(8), rely=0.5, anchor='w')
        self.time_label = tk.Label(clocks, bg=ui.STAGE, fg=ui.TEXT, font=(ui.DIGITS, 11), bd=0)
        self.time_label.pack(side='left')
        self.total_label = tk.Label(clocks, bg=ui.STAGE, fg=ui.FAINT, font=(ui.DIGITS, 11), bd=0)
        self.total_label.pack(side='left')
        self.play_bar, self.crop_bar = tk.Frame(bar, bg=ui.STAGE), tk.Frame(bar, bg=ui.STAGE)
        self.back_button = self.button(self.play_bar, '', lambda: self.step_frame(-1), 'back', 'ghost', tip='上一帧  ←')
        self.play_button = self.button(self.play_bar, '', self.toggle_play, 'play', height=40, icon_size=19, round_shape=True, tip='播放 / 暂停  空格')
        self.next_button = self.button(self.play_bar, '', lambda: self.step_frame(1), 'next', 'ghost', tip='下一帧  →')
        for item in (self.back_button, self.play_button, self.next_button):
            item.pack(side='left', padx=px(5))
        self.label(self.crop_bar, '拖出要保留的区域', 10, ui.DIM).pack(side='left', padx=(0, px(12)))
        self.button(self.crop_bar, '取消', self.cancel_crop).pack(side='left', padx=(0, px(6)))
        self.button(self.crop_bar, '完成', self.finish_crop, 'check', 'primary').pack(side='left')

        side = ui.Card(win, self.scale, pad=16)
        side.configure(width=px(300))
        side.grid(row=1, column=1, sticky='ns', padx=(gap, edge))
        self.panel = side.body

        self.name_font = tkfont.Font(win, family=FONT, size=8)
        self.pad, self.ruler_h, self.head_w = px(10), px(24), px(126)
        self.clip_h, self.lane_h, self.over_h, self.audio_h, self.empty_h = px(54), px(27), px(40), px(34), px(30)
        self.shown_height = 0
        self.lower = lower = ui.Card(win, self.scale, pad=10)
        lower.grid(row=2, column=0, columnspan=2, sticky='ew', padx=edge, pady=(gap, px(14)))
        tools = tk.Frame(lower.body, bg=ui.CARD)
        tools.pack(fill='x', pady=(0, px(6)))
        self.split_button = self.button(tools, '分割', self.split, 'scissors', 'ghost', tip='切开选中的片段  S')
        self.delete_button = self.button(tools, '删除', self.delete, 'trash', 'ghost', tip='删除选中内容  Delete')
        self.caption_button = self.button(tools, '文字', self.add_caption, 'text', 'ghost', tip='在播放头处添加文字')
        self.audio_button = self.button(tools, '音频', lambda: self.choose_files('audio'), 'music', 'ghost', tip='在播放头处添加音乐或配音')
        for item in (self.split_button, self.delete_button):
            item.pack(side='left', padx=(0, px(2)))
        tk.Frame(tools, bg=ui.HOVER, width=1).pack(side='left', fill='y', padx=px(8), pady=px(9))
        for item in (self.caption_button, self.audio_button):
            item.pack(side='left', padx=(0, px(2)))
        self.button(tools, '', self.zoom_fit, 'fit', 'ghost', tip='显示全部').pack(side='right')
        self.button(tools, '', lambda: self.zoom(1.5), 'plus', 'ghost', tip='放大时间轴  Ctrl+滚轮').pack(side='right')
        self.zoom_slider = ui.Slider(tools, self.scale, 0.0, 1.0, 0.0, self.zoom_slid, width=120, whole=False)
        self.zoom_slider.pack(side='right')
        self.button(tools, '', lambda: self.zoom(1 / 1.5), 'minus', 'ghost', tip='缩小时间轴').pack(side='right')
        area = tk.Frame(lower.body, bg=ui.CARD)
        area.pack(fill='x')
        self.heads = tk.Canvas(area, bg=ui.CARD, highlightthickness=0, width=self.head_w)
        self.heads.pack(side='left')
        self.heads.bind('<ButtonRelease-1>', self.head_click)
        self.heads.bind('<Motion>', lambda e: self.heads.configure(cursor='hand2' if self.head_at(e) else ''))
        self.heads.bind('<MouseWheel>', self.wheel)
        self.line = tk.Canvas(area, bg=ui.CARD, highlightthickness=0, width=1)
        self.line.pack(side='left', fill='x', expand=True)
        self.scroll = ui.Scrollbar(lower.body, self.scale, self.scroll_to)
        self.scroll.pack(fill='x', padx=(self.head_w, 0))
        self.line.configure(xscrollcommand=self.scroll.set)
        self.arrange_rows()
        self.line.bind('<Configure>', lambda e: self.zoom_fit() if self.fitted else self.schedule_draw())
        self.line.bind('<ButtonPress-1>', self.line_press)
        self.line.bind('<B1-Motion>', self.line_drag)
        self.line.bind('<ButtonRelease-1>', self.line_release)
        self.line.bind('<Motion>', self.line_hover)
        self.line.bind('<MouseWheel>', self.wheel)
        self.line.bind('<Shift-MouseWheel>', lambda e: self.scroll_to('scroll', -1 if e.delta > 0 else 1, 'units'))
        self.line.bind('<Control-MouseWheel>', lambda e: self.zoom(1.25 if e.delta > 0 else 0.8, e.x))

    def arrange_rows(self):
        """Lay the tracks out top to bottom, always with an empty one above and below to drop things on."""
        gap, y, rows = self.px(5), self.px(28), []

        def add(kind, height, track=None):
            nonlocal y
            rows.append(Row(kind, track, y, height))
            y += height + gap
        self.caption_lanes = self.lanes()
        add('text', self.lane_h * (max(self.caption_lanes.values(), default=0) + 1))
        for kind, height in (('video', self.over_h), ('audio', self.audio_h)):
            if kind == 'video':
                add(kind, self.empty_h)
            for track in self.project.tracks:
                if track.kind == kind:
                    add(kind, height, track)
            if kind == 'video':
                add('main', self.clip_h)
            else:
                add(kind, self.empty_h)
        self.rows, self.content_h = rows, y
        self.cap_y, self.clip_y = rows[0].y, next(row.y for row in rows if row.kind == 'main')
        # The settings beside the preview need their room; what does not fit here scrolls.
        room = self.win.winfo_height() - self.px(136 + 356)
        height = min(y, max(self.px(240), min(self.px(340), room)))
        if height != self.shown_height:
            self.shown_height = height
            for canvas in (self.line, self.heads):
                canvas.configure(height=height)
            self.lower.configure(height=height + self.px(34 + 6 + 10) + self.lower.pad * 2)

    def wheel(self, event):
        """Up and down through the tracks when they do not all fit, otherwise along the time."""
        step = -1 if event.delta > 0 else 1
        if self.content_h > self.line.winfo_height() + 1:
            self.line.yview_scroll(step, 'units')
            self.heads.yview_moveto(self.line.yview()[0])
            self.schedule_draw()
        else:
            self.scroll_to('scroll', step, 'units')

    def heading(self, text, note=''):
        self.label(self.panel, text, 13).pack(anchor='w')
        self.clip_note = self.label(self.panel, note, 9, ui.DIM, wraplength=self.px(266), justify='left')
        self.clip_note.pack(anchor='w', pady=(self.px(5), self.px(4)))

    def section(self, text):
        self.label(self.panel, text, 9, ui.DIM).pack(anchor='w', pady=(self.px(12), self.px(6)))

    def chips(self, options, value, command, columns=5):
        item = ui.Chips(self.panel, self.scale, options, value, command, columns)
        item.pack(fill='x')
        return item

    def slider(self, text, low, high, value, show, command, mark=None):
        """show(value) is the text beside the label."""
        row = tk.Frame(self.panel, bg=ui.CARD)
        row.pack(fill='x', pady=(self.px(12), self.px(2)))
        self.label(row, text, 9, ui.DIM).pack(side='left')
        number = tk.Label(row, text=show(round(value)), bg=ui.CARD, fg=ui.TEXT, font=(ui.DIGITS, 10), bd=0)
        number.pack(side='right')

        def moved(raw):
            number.configure(text=show(raw))
            command(raw)
        item = ui.Slider(self.panel, self.scale, low, high, round(value), moved, lambda: setattr(self, 'last_merge', None), mark)
        item.pack(fill='x')
        return item

    def switch(self, text, value, command):
        item = ui.Switch(self.panel, self.scale, text, value, command)
        item.pack(fill='x', pady=(self.px(8), 0))
        return item

    def build_panel(self):
        """Settings for whatever is selected, or the export page."""
        for child in self.panel.winfo_children():
            child.destroy()
        self.progress = None
        if self.page == 'export':
            self.build_export()
        elif self.selection and self.selection[0] == 'gap':
            self.build_gap(self.selection[1])
        elif self.selection:
            (self.build_caption if self.selection[0] == 'caption' else self.build_clip)(self.selection[1])
        else:
            self.build_help()
        self.update_note()

    def clip_of(self, ident):
        """The clip itself, on whichever track it is."""
        layer = self.project.layer(ident)
        return layer.clip if layer else self.project.clip(ident)

    def change(self, ident, merge=None, **changes):
        layer = self.project.layer(ident)
        self.commit(self.project.set_layer(ident, clip=core.replace(layer.clip, **changes)) if layer
                    else self.project.set_clip(ident, **changes), merge)

    def build_gap(self, ident):
        self.heading('空白', '这一段没有视频，导出时是黑屏。')
        self.button(self.panel, '删除空白，后面的片段前移', self.delete).pack(fill='x', pady=(self.px(12), 0))
        if sum(bool(clip.gap) for clip in self.project.clips) > 1:
            self.button(self.panel, '删除 V1 上的全部空白', self.close_gaps).pack(fill='x', pady=(self.px(8), 0))

    def build_clip(self, ident):
        px, clip, layer = self.px, self.clip_of(ident), self.project.layer(ident)
        sound = layer and layer.kind == 'audio'
        name = Path(clip.media.path).name
        self.heading(name if len(name) <= 18 else name[:10] + '…' + name[-7:])
        self.slider('速度', 0, len(core.SPEEDS) - 1, core.SPEEDS.index(clip.speed), lambda v: speed_text(core.SPEEDS[v]),
                    lambda v: self.change(ident, ('speed', ident), speed=core.SPEEDS[v]), core.SPEEDS.index(1.0))
        if sound:
            self.slider('音量', 0, 200, clip.volume, lambda v: f'{v}%' if v else '静音',
                        lambda v: self.change(ident, ('volume', ident), volume=v), 100)
            return
        if layer:
            self.slider('大小', 5, 100, layer.scale * 100, '{}%'.format,
                        lambda v: self.commit(self.project.set_layer(ident, scale=v / 100), ('scale', ident)))
        row = tk.Frame(self.panel, bg=ui.CARD)
        row.pack(fill='x', pady=(px(18), 0))
        self.button(row, '裁剪画面', self.start_crop, 'crop').pack(side='left', padx=(0, px(6)))
        if clip.crop:
            self.button(row, '还原', lambda: self.change(ident, crop=None), kind='ghost').pack(side='left')

    def build_caption(self, ident):
        px, cap = self.px, self.project.caption(ident)
        self.heading('文字')
        box = ui.Card(self.panel, self.scale, ui.RAISED, radius=8, pad=8)
        box.configure(height=px(76))
        box.pack(fill='x', pady=(px(8), 0))
        entry = self.caption_entry = tk.Text(box.body, height=1, width=1, font=(FONT, 11), bd=0, wrap='char', undo=True,
                                             highlightthickness=0, bg=ui.RAISED, fg=ui.TEXT, insertbackground=ui.TEXT,
                                             insertwidth=px(1.5), selectbackground=RED, selectforeground='white')
        entry.insert('1.0', cap.text)
        entry.pack(fill='both', expand=True)
        entry.edit_reset()

        def typed(event):
            # Unlike key events, this also covers input methods and pasting.
            if entry.edit_modified():
                entry.edit_modified(False)
                self.commit(self.project.set_caption(ident, text=entry.get('1.0', 'end-1c')), ('text', ident))
        entry.bind('<<Modified>>', typed)
        entry.bind('<Escape>', lambda e: self.win.focus_set())
        self.slider('大小', 2, 25, cap.size, str,
                    lambda v: self.commit(self.project.set_caption(ident, size=float(v)), ('size', ident)))
        self.section('颜色')
        row = tk.Frame(self.panel, bg=ui.CARD)
        row.pack(fill='x')
        for color in COLORS:
            size, on = px(30), color == cap.color
            swatch = tk.Canvas(row, width=size, height=size, bg=ui.CARD, highlightthickness=0, cursor='hand2')
            if on:
                swatch.create_image(size / 2, size / 2, image=ui.shape(swatch, size, size, size, None, RED, px(2)))
            dot = px(20)
            swatch.create_image(size / 2, size / 2, image=ui.shape(swatch, dot, dot, dot, color, ui.FAINT, 1))
            swatch.bind('<ButtonRelease-1>', lambda e, c=color: self.commit(self.project.set_caption(ident, color=c)))
            swatch.pack(side='left', padx=(0, px(10)))
        self.switch('半透明底色', cap.box, lambda v: self.commit(self.project.set_caption(ident, box=v)))

    def build_help(self):
        px = self.px
        self.heading('快捷操作', '点击片段可以修改它，拖动两端裁掉头尾。左右拖动可以放到任意位置，拖到 V2、V3 就叠加在 V1 的画面上。')
        for keys, text in HELP:
            row = tk.Frame(self.panel, bg=ui.CARD)
            row.pack(fill='x', pady=(px(9), 0))
            self.label(row, text, 9, ui.DIM).pack(side='left')
            for key in reversed(keys):
                ui.KeyCap(row, self.scale, key).pack(side='right', padx=(px(4), 0))

    def build_export(self):
        px, project = self.px, self.project
        w, h = project.output_size()
        self.heading('导出视频', f'{w} × {h}  ·  {float(project.output_fps()):g} 帧  ·  {clock(project.duration, False)}')
        if self.export_cancel:
            self.section('正在导出，可以继续剪辑')
            self.progress = ui.Progress(self.panel, self.scale)
            self.progress.value = self.export_value
            self.progress.pack(fill='x', pady=(px(4), px(8)))
            self.progress_note = self.label(self.panel, self.export_note, 9, ui.DIM)
            self.progress_note.pack(anchor='w')
            self.button(self.panel, '取消导出', self.cancel_export).pack(side='bottom', fill='x')
            return
        self.section('分辨率')
        names = [('自动', core.FOLLOW), *((name.split(' / ')[-1], name) for name in core.RESOLUTIONS)]
        self.chips(names, project.resolution, lambda v: self.commit(core.replace(self.project, resolution=v)))
        self.section('帧率')
        self.chips([('自动', core.FOLLOW), *((rate, rate) for rate in core.FRAME_RATES)], project.fps,
                   lambda v: self.commit(core.replace(self.project, fps=v)))
        self.label(self.panel, '自动：与第一个片段相同', 9, ui.FAINT).pack(anchor='w', pady=(px(8), 0))
        self.button(self.panel, '选择位置并导出', self.choose_export, 'export', 'primary', height=38).pack(side='bottom', fill='x')
        if self.exported:
            self.button(self.panel, '打开所在文件夹', self.open_folder, 'folder').pack(side='bottom', fill='x', pady=(0, px(8)))
            name = self.exported.name
            row = tk.Frame(self.panel, bg=ui.CARD)
            row.pack(side='bottom', fill='x', pady=(0, px(10)))
            tk.Label(row, image=self.icon('check', 16, GREEN), bg=ui.CARD, bd=0).pack(side='left', padx=(0, px(6)))
            self.label(row, '已导出 ' + (name if len(name) <= 24 else name[:14] + '…' + name[-8:]), 9, GREEN).pack(side='left')

    def bind_keys(self):
        def key(sequence, action):
            def handler(event):
                # Typing in the caption box must not trigger shortcuts.
                if isinstance(self.win.focus_get(), tk.Text):
                    return None
                self.settle()
                action()
                return 'break'
            self.win.bind(sequence, handler)
        for sequence, action in {
            '<space>': self.toggle_play, 's': self.split, 'S': self.split, '<Delete>': self.delete,
            '<Shift-Delete>': lambda: self.delete(close=True),
            '<Control-z>': self.undo, '<Control-y>': self.redo, '<Control-Z>': self.redo,
            '<Left>': lambda: self.step_frame(-1), '<Right>': lambda: self.step_frame(1), '<Home>': lambda: self.seek(0),
            '<End>': lambda: self.seek(self.project.duration), '<Escape>': self.escape,
            '<Return>': lambda: self.finish_crop() if self.crop_id else None,
        }.items():
            key(sequence, action)
        # Clicking anywhere outside the text box hands the keyboard back to the shortcuts.
        self.win.bind('<ButtonPress-1>', lambda e: None if isinstance(e.widget, tk.Text) else self.win.focus_set())

    # State -------------------------------------------------------------------
    def commit(self, project, merge=None):
        """Adopt an edit. Consecutive edits with the same merge key undo as one."""
        project = project.sync_sound(self.project)
        if project == self.project:
            return
        if not merge or merge != self.last_merge:
            self.undo_stack.append(self.project)
            del self.undo_stack[:-200]
        self.redo_stack.clear()
        self.last_merge = merge
        self.dirty = True
        self.adopt(project, rebuild=not merge)

    def adopt(self, project, rebuild=True):
        self.stop()
        self.project = project
        self.crop_id = None
        if self.selection:
            kind, ident = self.selection
            if not getattr(project, kind)(ident):
                self.selection, rebuild = None, True
        self.t = min(self.t, project.duration)
        if rebuild or self.page:
            self.build_panel()
        if self.fitted:
            self.zoom_fit()
        self.update_note()
        self.update_controls()
        self.schedule_draw()
        self.refresh()

    def undo(self):
        self.step(self.undo_stack, self.redo_stack)

    def redo(self):
        self.step(self.redo_stack, self.undo_stack)

    def step(self, source, target):
        if source:
            target.append(self.project)
            self.last_merge, self.dirty = None, True
            self.adopt(source.pop())

    def select(self, selection):
        if selection != self.selection or self.page:
            self.selection, self.last_merge, self.page = selection, None, None
            self.crop_id = None
            self.build_panel()
            self.update_controls()
            self.schedule_draw()
            self.refresh()

    def update_note(self):
        if self.page or not self.selection or self.selection[0] == 'gap':
            return
        kind, ident = self.selection
        if kind == 'caption':
            cap = self.project.caption(ident)
            text = clock(cap.end - cap.start)
        else:
            text = clock(self.clip_of(ident).length)
        self.clip_note.configure(text=f'时长 {text}')

    def update_controls(self):
        has = self.project.duration > 0
        self.play_button.set(icon='pause' if self.playback else 'play')
        for item in (self.play_button, self.back_button, self.next_button, self.caption_button, self.split_button):
            item.set(enabled=has)
        self.delete_button.set(enabled=bool(self.selection))
        self.undo_button.set(enabled=bool(self.undo_stack))
        self.redo_button.set(enabled=bool(self.redo_stack))
        self.export_button.set(enabled=has or self.export_cancel is not None)
        shown, hidden = (self.crop_bar, self.play_bar) if self.crop_id else (self.play_bar, self.crop_bar)
        hidden.place_forget()
        shown.place(relx=0.5, rely=0.5, anchor='center')
        self.show_time()

    def show_time(self):
        self.time_label.configure(text=clock(self.t))
        self.total_label.configure(text=f'  /  {clock(self.project.duration)}')

    def step_frame(self, count):
        self.seek(self.t + count / float(self.project.output_fps()))

    # Import ------------------------------------------------------------------
    def choose_files(self, place=None):
        self.stop()
        title, types = FILE_TYPES[place]
        paths = filedialog.askopenfilenames(parent=self.win, title=title, filetypes=[*types, ('所有文件', '*.*')],
                                            initialdir=str(self.folder) if self.folder.is_dir() else str(Path.home()))
        if paths:
            self.import_files(paths, place)

    def import_files(self, paths, place=None):
        """place: None for the main track (sound files go to an audio track), 'video' to cover it, or 'audio'."""
        self.importing += 1
        self.say('正在读取文件…')

        def worker():
            medias, errors = [], []
            for path in paths:
                try:
                    medias.append(core.probe(path))
                except ValueError as exc:
                    errors.append(str(exc))
                except Exception as exc:
                    errors.append(f'{Path(path).name}：{exc}')
            self.events.put(('import', (medias, place), errors))
        threading.Thread(target=worker, daemon=True).start()

    def imported(self, medias, place, errors):
        self.importing -= 1
        self.settle()
        project, end, t, added = self.project, self.project.main_end, self.t, None
        first = not project.clips and not project.layers
        kinds = [('audio' if media.sound_only else place if project.duration or place == 'audio' else None, media) for media in medias]
        project = project.add(media for kind, media in kinds if not kind).separate_sound()
        for kind, media in kinds:
            if kind == 'audio' and not media.has_audio:
                errors.append(f'{Path(media.path).name} 没有声音')
            elif kind:
                project, added = project.add_layer(media, t, kind)
                t = project.layer(added).end
                project = project.separate_sound() if kind == 'video' else project
        for media in medias:
            self.sounds.prepare(media)
        if not self.importing:
            self.say('')
        if project != self.project:
            untouched, more = not self.dirty, len(project.clips) > len(self.project.clips)
            self.commit(project)
            if first and untouched:
                # Just opening files is not work that needs a "discard?" prompt.
                self.undo_stack.clear()
                self.dirty = False
                self.update_controls()
            elif more:
                self.seek(end)
            if added:
                self.select(('layer', added))
                if not project.duration:
                    self.say('音频已放到音频轨道，再导入一段视频就能播放', 6)
        if errors:
            messagebox.showerror('有文件无法导入', '\n'.join(errors), parent=self.win)

    # Playback ------------------------------------------------------------------
    def toggle_play(self):
        if self.playback:
            self.stop()
            return
        if not self.project.duration:
            return
        self.cancel_crop()
        if self.t >= self.project.duration - 0.02:
            self.seek(0)
        if not all(self.sounds.ready(c.media) for c in (*self.project.clips, *(item.clip for item in self.project.layers))):
            self.say('声音还在准备，这次先播放画面', 3)
        self.playback = Playback(self.project.flattened(), self.t, self.sounds)
        self.update_controls()

    def stop(self):
        if self.playback:
            self.playback.stop()
            self.playback = None
            self.update_controls()

    def seek(self, t):
        self.stop()
        self.t = max(0.0, min(t, self.project.duration))
        self.move_playhead(follow=True)
        self.show_time()
        self.refresh()

    def refresh(self):
        if self.closed or not hasattr(self, 'frames'):
            return
        if self.project.duration:
            self.frames.request(self.project.flattened(), self.t, self.stage(), self.crop_id)
        else:
            self.preview_image = self.preview_picture = None
            self.draw_view()

    def stage(self):
        margin = self.px(8)
        return max(16, self.view.winfo_width() - margin * 2), max(16, self.view.winfo_height() - margin * 2)

    def tick(self):
        if self.closed:
            return
        while not self.events.empty():
            action, value, extra = self.events.get_nowait()
            if action == 'import':
                self.imported(*value, extra)
            elif action == 'progress':
                self.show_progress(value, extra)
            elif action == 'export':
                self.export_done(value, extra)
            if self.closed:
                return
        if self.playback:
            if self.playback.finished:
                self.t = self.project.duration
                self.stop()
            else:
                self.t = self.playback.position
            number = int(self.t * float(self.project.output_fps()))
            if number != self.shown_frame:
                self.shown_frame = number
                self.refresh()
            self.move_playhead(follow=True)
            self.show_time()
        picture = None
        while not self.frames.results.empty():
            picture, problem = self.frames.results.get_nowait()
            self.preview_problem = problem
        if picture is not None and self.project.duration:
            self.preview_picture = picture
            self.preview_image = ImageTk.PhotoImage(picture, master=self.win)
            self.draw_view()
        elif picture is None and getattr(self, 'preview_problem', None):
            self.preview_image = None
            self.draw_view(self.preview_problem)
            self.preview_problem = None
        found = False
        while not self.thumbnails.results.empty():
            key, image = self.thumbnails.results.get_nowait()
            self.thumbs[key] = image
            found = True
        if found or len(self.sounds.peaks) != self.peak_count:
            self.peak_count = len(self.sounds.peaks)
            self.schedule_draw(80)
        if getattr(self, 'say_until', None) and time.monotonic() > self.say_until:
            self.say('')
        self.win.after(12, self.tick)

    def say(self, text, seconds=None):
        self.status.configure(text=text)
        self.say_until = time.monotonic() + seconds if seconds else None

    # Preview -------------------------------------------------------------------
    def draw_view(self, problem=None):
        c, px = self.view, self.px
        c.delete('all')
        w, h = c.winfo_width(), c.winfo_height()
        if not self.preview_image:
            if problem or self.importing or self.project.duration:
                c.create_text(w / 2, h / 2, fill=ui.DIM, font=(FONT, 11), justify='center',
                              text=problem or ('正在读取文件…' if self.importing else ''))
                return
            y = h / 2 - px(52)
            c.create_image(w / 2, y, image=ui.icon(c, 'film', px(44), ui.FAINT, 1.4))
            c.create_text(w / 2, y + px(50), fill=ui.TEXT, font=(FONT, 13), text='导入视频开始剪辑')
            c.create_text(w / 2, y + px(76), fill=ui.DIM, font=(FONT, 9), text='支持 MP4、MOV、MKV 等格式，可一次选择多个')
            c.create_image(w / 2, y + px(116), image=ui.shape(c, px(120), px(36), px(8), RED))
            c.create_text(w / 2, y + px(116), fill='white', font=(FONT, 10), text='选择视频')
            return
        iw, ih = self.preview_image.width(), self.preview_image.height()
        x, y = (w - iw) // 2, (h - ih) // 2
        self.preview_box = x, y, iw, ih
        if self.crop_id:
            a, b, cw, ch = self.crop_box
            box = tuple(round(v) for v in (a * iw, b * ih, (a + cw) * iw, (b + ch) * ih))
            dimmed = self.preview_picture.point(DARKEN)
            if box[2] > box[0] and box[3] > box[1]:
                dimmed.paste(self.preview_picture.crop(box), box[:2])
            self.crop_image = ImageTk.PhotoImage(dimmed, master=self.win)
            c.create_image(x, y, image=self.crop_image, anchor='nw')
            x1, y1, x2, y2 = x + box[0], y + box[1], x + box[2], y + box[3]
            for i in (1, 2):
                c.create_line(x1 + (x2 - x1) * i / 3, y1, x1 + (x2 - x1) * i / 3, y2, fill='#c9ced8', stipple='gray50')
                c.create_line(x1, y1 + (y2 - y1) * i / 3, x2, y1 + (y2 - y1) * i / 3, fill='#c9ced8', stipple='gray50')
            c.create_rectangle(x1, y1, x2, y2, outline='white', width=px(1.5))
            for hx in (x1, x2):
                for hy in (y1, y2):
                    c.create_image(hx, hy, image=ui.shape(c, px(12), px(12), px(12), '#ffffff', RED, px(2)))
            clip = core.replace(self.clip_of(self.crop_id), crop=tuple(self.crop_box))
            _, _, pw, ph = clip.crop_pixels()
            ty = min(max(y + px(16), y1 + px(18)), y + ih - px(12))
            c.create_image((x1 + x2) / 2, ty, image=ui.shape(c, px(96), px(24), px(6), (13, 14, 18, 200)))
            c.create_text((x1 + x2) / 2, ty, fill='white', font=(ui.DIGITS, 9), text=f'{pw} × {ph}')
            return
        c.create_image(x, y, image=self.preview_image, anchor='nw')
        layer = self.selected_overlay()
        if layer:
            x1, y1, x2, y2 = self.overlay_box(layer)
            c.create_rectangle(x1, y1, x2, y2, outline=RED, width=max(1, px(1.5)))
            for hx in (x1, x2):
                for hy in (y1, y2):
                    c.create_image(hx, hy, image=ui.shape(c, px(12), px(12), px(12), '#ffffff', RED, px(2)))
        if self.selection and self.selection[0] == 'caption' and not self.playback and not self.project.text_hidden:
            cap = self.project.caption(self.selection[1])
            if cap.start <= self.t < cap.end and cap.text.strip():
                x1, y1, x2, y2 = self.caption_box(cap)
                m = px(4)
                c.create_image(x1 - m, y1 - m, anchor='nw', image=ui.shape(c, x2 - x1 + m * 2, y2 - y1 + m * 2, px(8), None, RED, max(1, px(1.5))))

    def fit_scale(self):
        space = max(50, self.line.winfo_width() - self.pad * 2 - self.px(8))
        return max(0.02, min(200.0, space / max(self.project.extent, 1.0)))

    def caption_box(self, cap):
        x, y, w, h = self.preview_box
        image, left, top = core.render_caption(cap, w, h)
        return x + left, y + top, x + left + image.width, y + top + image.height

    def overlay_box(self, layer):
        x, y, w, h = self.preview_box
        left, top, wide, high = core.layer_box(layer, w, h)
        return x + left, y + top, x + left + wide, y + top + high

    def selected_overlay(self):
        """The selected overlay while its frame should be drawn in the preview."""
        layer = self.selection and self.project.layer(self.selection[1])
        if layer and not self.playback and layer in self.shown_overlays():
            return layer
        return None

    def shown_overlays(self):
        return [layer for layer in self.project.overlays() if layer.at - 1e-6 <= self.t < layer.end]

    def view_press(self, event):
        self.win.focus_set()
        self.drag = None
        if not self.preview_image:
            if not self.project.duration and not self.importing:
                self.choose_files()
            return
        x, y, w, h = self.preview_box
        fx, fy = (event.x - x) / w, (event.y - y) / h
        if self.crop_id:
            a, b, cw, ch = self.crop_box
            near = self.px(12)
            corner = next(((ox, oy) for cx, ox in ((a, a + cw), (a + cw, a)) for cy, oy in ((b, b + ch), (b + ch, b))
                           if abs((fx - cx) * w) < near and abs((fy - cy) * h) < near), None)
            whole = cw > 0.999 and ch > 0.999
            if corner:
                self.drag = 'crop', corner
            elif not whole and a < fx < a + cw and b < fy < b + ch:
                self.drag = 'crop_move', (fx - a, fy - b)
            else:
                self.drag = 'crop', (max(0, min(1, fx)), max(0, min(1, fy)))
            return
        self.stop()
        layer = self.selected_overlay()
        if layer:
            x1, y1, x2, y2 = self.overlay_box(layer)
            if min(abs(event.x - x1), abs(event.x - x2)) < self.px(9) and min(abs(event.y - y1), abs(event.y - y2)) < self.px(9):
                middle = (x1 + x2) / 2, (y1 + y2) / 2
                self.last_merge = None
                self.drag = 'size', (layer.id, layer.scale, middle, max(1.0, math.dist(middle, (event.x, event.y))))
                return
        for cap in () if self.project.text_hidden else reversed(self.project.captions):
            if cap.start <= self.t < cap.end and cap.text.strip():
                x1, y1, x2, y2 = self.caption_box(cap)
                if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                    self.select(('caption', cap.id))
                    self.last_merge = None
                    self.drag = 'caption', (cap.id, fx - cap.x, fy - cap.y)
                    return
        for layer in reversed(self.shown_overlays()):
            x1, y1, x2, y2 = self.overlay_box(layer)
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                self.select(('layer', layer.id))
                self.last_merge = None
                self.drag = 'place', (layer.id, fx - layer.x, fy - layer.y)
                return
        found = self.project.locate(self.t)
        self.select(('clip', found[0].id) if found else None)

    def view_drag(self, event):
        if not self.drag:
            return
        x, y, w, h = self.preview_box
        fx, fy = (event.x - x) / w, (event.y - y) / h
        kind, data = self.drag
        if kind == 'crop':
            fx, fy = max(0.0, min(1.0, fx)), max(0.0, min(1.0, fy))
            self.crop_box = [min(fx, data[0]), min(fy, data[1]), abs(fx - data[0]), abs(fy - data[1])]
            self.draw_view()
        elif kind == 'crop_move':
            _, _, cw, ch = self.crop_box
            self.crop_box = [max(0.0, min(1 - cw, fx - data[0])), max(0.0, min(1 - ch, fy - data[1])), cw, ch]
            self.draw_view()
        elif kind == 'caption':
            ident, dx, dy = data
            self.commit(self.project.set_caption(ident, x=max(0.0, min(1.0, fx - dx)), y=max(0.0, min(1.0, fy - dy))),
                        ('place', ident))

        elif kind == 'place':
            ident, dx, dy = data
            self.commit(self.project.set_layer(ident, x=max(0.0, min(1.0, fx - dx)), y=max(0.0, min(1.0, fy - dy))), ('place', ident))
        elif kind == 'size':
            ident, scale, middle, distance = data
            scale = max(0.05, min(1.0, scale * math.dist(middle, (event.x, event.y)) / distance))
            self.commit(self.project.set_layer(ident, scale=scale), ('scale', ident))

    def view_release(self, event):
        if self.drag and self.drag[0] == 'size':
            self.build_panel()
        if self.drag and self.drag[0] == 'crop':
            clip = self.clip_of(self.crop_id)
            if self.crop_box[2] * clip.media.width < 32 or self.crop_box[3] * clip.media.height < 32:
                self.crop_box = list(clip.crop or (0.0, 0.0, 1.0, 1.0))  # A click, not a rectangle.
                self.draw_view()
        self.drag = self.last_merge = None

    def start_crop(self):
        ident = self.selection[1]
        clip, layer = self.clip_of(ident), self.project.layer(ident)
        self.stop()
        a, b = (layer.at, layer.end) if layer else next((a, b) for item, a, b in self.project.spans() if item.id == ident)
        if not a <= self.t < b:
            self.seek(a)
        self.crop_id, self.crop_box = ident, list(clip.crop or (0.0, 0.0, 1.0, 1.0))
        self.update_controls()
        self.refresh()

    def finish_crop(self):
        ident, box = self.crop_id, tuple(self.crop_box)
        if box[2] > 0.995 and box[3] > 0.995:
            box = None
        self.cancel_crop()
        self.change(ident, crop=box)

    def cancel_crop(self):
        if self.crop_id:
            self.crop_id = None
            self.update_controls()
            self.refresh()

    def escape(self):
        if self.crop_id:
            self.cancel_crop()
        else:
            self.select(None)

    # Edit commands ---------------------------------------------------------------
    def split(self):
        """Cut only on the track of the selection; without one, the picture on V1."""
        kind, ident = self.selection or ('clip', None)
        project, t = self.project, self.t
        if kind == 'layer':
            track = project.layer(ident).track
            found = next((item.id for item in project.layers if item.track == track and item.at < t < item.end), None)
            cut = found and project.split_layer(found, t)
        elif kind == 'caption':
            cap = project.caption(ident)
            found = ident if cap.start < t < cap.end else None
            cut = found and project.split_caption(found, t)
        else:
            kind, found = 'clip', project.locate(t)
            cut = found and project.split(t)
        if not found:
            self.say('播放头不在选中的片段上' if ident else '播放头处没有片段', 3)
        elif cut is project:
            self.say('离片段边缘太近，无法在这里分割', 3)
        else:
            self.commit(cut)
            items = {'layer': cut.layers, 'caption': cut.captions}.get(kind)
            self.select((kind, max(item.id for item in items) if items else cut.locate(t)[0].id))

    def close_gaps(self):
        project = self.project
        for clip in project.clips:
            if clip.gap:
                project = project.close_gap(clip.id)
        self.commit(project)

    def delete(self, close=False):
        """Remove the selection. A main clip leaves its place empty unless `close` is set."""
        if not self.selection:
            return
        kind, ident = self.selection
        if kind in ('caption', 'layer'):
            self.commit(self.project.remove_caption(ident) if kind == 'caption' else self.project.remove_layer(ident))
            return
        start = next(a for c, a, _ in self.project.spans() if c.id == ident)
        if kind == 'gap':
            start -= self.project.clip(ident).gap
            self.commit(self.project.close_gap(ident))
        elif close:
            a, b = next((a, b) for c, a, b in self.project.spans() if c.id == ident)
            self.commit(self.project.clear_clip(ident).cut_time(a, b))
        else:
            index = self.project.index(ident)
            self.commit(self.project.clear_clip(ident))
            if index < len(self.project.clips):  # Pressing Delete again closes the gap.
                self.select(('gap', self.project.clips[index].id))
        self.seek(start)

    def add_caption(self):
        if not self.project.duration:
            return
        self.stop()
        project, ident = self.project.add_caption('输入文字', self.t)
        self.commit(project)
        self.select(('caption', ident))
        cap = self.project.caption(ident)
        if not cap.start <= self.t < cap.end:
            self.seek(cap.start)
        self.caption_entry.focus_set()
        self.caption_entry.tag_add('sel', '1.0', 'end-1c')

    # Timeline -------------------------------------------------------------------
    def x(self, t):
        return self.pad + t * self.pps

    def time_at(self, event):
        return max(0.0, min(self.project.duration, (self.line.canvasx(event.x) - self.pad) / self.pps))

    def zoom_fit(self):
        self.fitted = True
        self.pps = self.fit_scale()
        self.zoom_slider.show(0.0)
        self.line.xview_moveto(0)
        self.schedule_draw()

    def zoom_slid(self, value):
        low = self.fit_scale()
        self.zoom(low * (600.0 / low) ** value / self.pps)

    def zoom(self, factor, anchor=None):
        if not self.project.duration:
            return
        width, low = max(1, self.line.winfo_width()), self.fit_scale()
        target = min(600.0, self.pps * factor)
        if target <= low * 1.001:
            self.zoom_fit()
            return
        if anchor is None:
            anchor = self.x(self.t) - self.line.canvasx(0)
            anchor = anchor if 0 <= anchor <= width else width / 2
        t = (self.line.canvasx(anchor) - self.pad) / self.pps
        self.fitted, self.pps = False, target
        self.zoom_slider.show(math.log(target / low) / math.log(600.0 / low))
        self.set_region()
        self.line.xview_moveto(max(0, self.x(t) - anchor) / self.region)
        self.schedule_draw()

    def set_region(self):
        self.region = max(self.line.winfo_width(), self.x(self.project.extent) + self.pad + self.px(6))
        height = max(self.content_h, self.line.winfo_height())
        self.line.configure(scrollregion=(0, 0, self.region, height), yscrollincrement=self.px(20))
        self.heads.configure(scrollregion=(0, 0, self.head_w, height))

    def scroll_to(self, *args):
        self.line.xview(*args)
        self.schedule_draw()

    def schedule_draw(self, delay=1):
        if self.redraw_job is None and not self.closed:
            self.redraw_job = self.win.after(delay, self.draw_line)

    def lanes(self):
        """Stack overlapping captions; anything past the third row shares it."""
        ends, result = [], {}
        for cap in sorted(self.project.captions, key=lambda c: c.start):
            lane = next((i for i, end in enumerate(ends) if end <= cap.start + 1e-6), len(ends))
            if lane == len(ends):
                ends.append(0.0)
            ends[lane] = cap.end
            result[cap.id] = min(lane, 2)
        return result

    def draw_line(self):
        self.redraw_job = None
        c, px, project = self.line, self.px, self.project
        self.arrange_rows()
        c.delete('all')
        self.drawn = {}
        self.set_region()
        self.draw_heads()
        left, width, top = c.canvasx(0), c.winfo_width(), c.canvasy(0)
        right, missing = left + width, []
        for row in self.rows:
            c.create_rectangle(left, row.y, right, row.y + row.height, fill=ui.LANE, outline='')
            if row.kind == 'main' and not project.clips:
                c.create_text(left + width / 2, row.y + row.height / 2, text='导入的视频会出现在这里', fill=ui.FAINT, font=(FONT, 10))
            elif row.kind != 'main' and not row.track and not (row.kind == 'text' and project.captions):
                text = {'text': '＋ 添加文字', 'video': '＋ 叠加视频，或把片段拖到这里', 'audio': '＋ 添加音乐或配音'}[row.kind]
                c.create_text(left + px(12), row.y + row.height / 2, text=text, anchor='w', fill=ui.FAINT, font=(FONT, 9))
        if self.selection and self.selection[0] == 'gap':
            clip, a = next((c, a) for c, a in project.positions() if c.id == self.selection[1])
            c.create_rectangle(self.x(a - clip.gap) + 1, self.clip_y + 1, self.x(a) - px(2), self.clip_y + self.clip_h - 1,
                               outline=RED, width=px(2), fill='#2c2f38')
        for row in self.rows:
            if row.kind == 'text':
                self.draw_captions(row, left, right)
            elif row.kind == 'main':
                for clip, a, b in project.spans():
                    # The gap between neighbours only shows on the main track, where they always touch.
                    self.draw_clip(clip, a, b, row, left, right, missing, False, px(2))
            elif row.track:
                for layer in project.layers:
                    if layer.track == row.track.id:
                        self.draw_clip(layer.clip, layer.at, layer.end, row, left, right, missing, row.track.muted, 1, layer)
        self.pictures = self.drawn  # Only what is on screen now is kept.
        self.thumbnails.request(missing)
        if project.duration and project.extent > project.duration + 0.01:
            x = self.x(project.duration)
            c.create_rectangle(x, self.rows[0].y, max(x, right), self.content_h, fill=ui.CARD, outline='', stipple='gray50')
            c.create_line(x, self.rows[0].y, x, self.content_h, fill=ui.DIM, dash=(4, 3))
            c.create_text(x + px(6), self.clip_y + self.clip_h / 2, text='视频到这里结束，后面不会导出', anchor='w', fill=ui.DIM, font=(FONT, 8))
        self.draw_drop()
        self.draw_ruler(left, right, top)
        # Dark edge first: the line has to stay visible on white recordings.
        c.create_line(0, 0, 0, 0, fill=ui.BG, width=px(1.5) + 2 * px(1.5), tags='head_edge')
        c.create_line(0, 0, 0, 0, fill='white', width=max(1, px(1.5)), tags='head')
        c.create_image(0, 0, image=ui.shape(c, px(11), px(15), px(4), '#ffffff'), anchor='n', tags='head_top')
        self.move_playhead()

    def draw_ruler(self, left, right, top):
        """Drawn last and at the visible top, so tracks scroll away under it."""
        c, px = self.line, self.px
        c.create_rectangle(left, top, right, top + self.ruler_h, fill=ui.CARD, outline='')
        step = next((s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)
                     if s * self.pps >= px(72)), 7200)
        for i in range(max(0, math.floor((left - self.pad) / self.pps / step)), math.ceil((right - self.pad) / self.pps / step) + 1):
            x = self.x(i * step)
            for part in range(1, 5):
                c.create_line(x + part * step * self.pps / 5, top + px(15), x + part * step * self.pps / 5, top + px(18), fill=ui.HOVER)
            c.create_line(x, top + px(11), x, top + px(18), fill=ui.FAINT)
            c.create_text(x + px(5), top + px(9), text=clock(i * step, step < 1), anchor='w', fill=ui.DIM, font=(ui.DIGITS, 8))

    def draw_heads(self):
        """Name and switches of every track."""
        c, px, project = self.heads, self.px, self.project
        c.delete('all')
        self.head_spots = []
        numbers = {'video': sum(row.kind == 'video' for row in self.rows) + 1, 'audio': 1}  # V1 is the main track.
        for row in self.rows:
            name, picture = {'text': ('文字', 'text'), 'video': ('V', 'film'), 'main': ('V1', 'film'), 'audio': ('A', 'music')}[row.kind]
            if row.kind in numbers:
                name = f'{name}{numbers[row.kind]}'
                numbers[row.kind] += -1 if row.kind == 'video' else 1
            y = row.y + min(row.height, self.clip_h) / 2
            empty = {'text': not project.captions, 'main': not project.clips}.get(row.kind, not row.track)
            c.create_image(px(10), y, image=self.icon(picture, 15, ui.FAINT if empty else ui.DIM))
            c.create_text(px(24), y, text=name, anchor='w', fill=ui.FAINT if empty else ui.TEXT, font=(FONT, 9))
            if empty:
                continue
            switches = []
            if row.kind == 'audio':
                switches.append(('sound_off' if row.track.muted else 'sound', row.track.muted, 'muted', row.track))
            if row.kind in ('text', 'video'):
                off = row.track.hidden if row.track else project.text_hidden
                switches.append(('eye_off' if off else 'eye', off, 'hidden', row.track))
            x = self.head_w - px(17)
            for picture, off, name, track in reversed(switches):
                c.create_image(x, y, image=self.icon(picture, 16, RED if off else ui.DIM))
                self.head_spots.append((x, y, name, track))
                x -= px(24)
        c.create_rectangle(0, c.canvasy(0), self.head_w, c.canvasy(0) + self.ruler_h, fill=ui.CARD, outline='')

    def head_at(self, event):
        x, y = event.x, self.heads.canvasy(event.y)
        if event.y < self.ruler_h:
            return None
        return next((spot for spot in getattr(self, 'head_spots', ()) if abs(x - spot[0]) <= self.px(12) and abs(y - spot[1]) <= self.px(13)), None)

    def head_click(self, event):
        found = self.head_at(event)
        if not found:
            return
        self.settle()
        _, _, name, track = found
        if track:
            self.commit(self.project.set_track(track.id, **{name: not getattr(track, name)}))
        else:
            self.commit(core.replace(self.project, text_hidden=not self.project.text_hidden))

    def draw_captions(self, row, left, right):
        c, px, hidden = self.line, self.px, self.project.text_hidden
        for cap in self.project.captions:
            y = row.y + self.caption_lanes[cap.id] * self.lane_h + px(2)
            chosen = self.selection == ('caption', cap.id)
            x1, x2 = round(self.x(cap.start)), round(self.x(cap.end))
            # Only the visible part becomes a picture, however far the user zooms in.
            v1, v2 = max(x1, round(left) - px(20)), min(x2, round(right) + px(20))
            if v2 - v1 < 2:
                continue
            fill = '#23302f' if hidden else '#2f6b66' if chosen else '#23504d'
            c.create_image(v1, y, anchor='nw', image=ui.shape(c, v2 - v1, self.lane_h - px(4), px(6), fill,
                                                              RED if chosen else None, px(2) if chosen else 0))
            text = ' '.join(cap.text.split()) or '（空）'
            room = int((v2 - max(v1, left) - px(16)) / px(12))
            if room > 0:
                c.create_text(max(v1, left) + px(9), y + (self.lane_h - px(4)) / 2, anchor='w', fill=ui.FAINT if hidden else '#c5f0ea',
                              font=(FONT, 8), text=text if len(text) <= room else text[:room - 1] + '…')

    def draw_drop(self):
        """Where the dragged item would land."""
        c, px = self.line, self.px
        kind, data = self.drag or (None, None)
        if kind not in ('move', 'layer_body') or not data.get('drop'):
            return
        at, target = data['drop']
        if target in ('insert', 'append'):
            rest = [k for k in self.project.clips if k.id != data['id']]
            spans = {k.id: (a, b) for k, a, b in self.project.spans()}
            x = self.x(spans[rest[at - 1].id][1] if target == 'append' else spans[rest[at].id][0]) - px(1)
            c.create_line(x, self.clip_y - px(3), x, self.clip_y + self.clip_h + px(3), fill='white', width=px(4), capstyle='round')
            return
        length = self.clip_of(data['id']).length
        x1, x2 = self.x(at), self.x(at + length)
        rows = [row for row in self.rows if row.kind == ('main' if target == 'main' else 'audio' if data.get('audio') else 'video')]
        row = next(row for row in rows if target == 'main' or (row.track.id if row.track else core.NEW) == target)
        c.create_rectangle(x1, row.y, x2, row.y + row.height, outline='white', width=px(2), fill='#4a5164', stipple='gray50')

    def waveform(self, clip, x1, v1, v2, height):
        """Mask with one bar per pixel, or None while the sound is not known yet."""
        peaks = self.sounds.peaks.get(clip.media.path) if hasattr(self, 'sounds') else None
        if peaks is None or not len(peaks) or clip.muted or not clip.volume:
            return None
        edges = (clip.start + (np.arange(v1, v2 + 1) - x1) / self.pps * clip.speed) * PEAKS
        edges = np.clip(edges.astype(int), 0, len(peaks) - 1)
        loud = np.maximum.reduceat(peaks[:edges[-1] + 1], edges[:-1])
        # The square root keeps quiet speech visible.
        bars = np.maximum(1, np.sqrt(np.minimum(1, loud * clip.volume / 100)) * height)
        rows = np.arange(height)[:, None]
        mask = abs(rows - (height - 1) / 2) <= bars / 2
        return Image.fromarray(mask.astype(np.uint8) * 255)

    def draw_clip(self, clip, a, b, row, left, right, missing, muted, gap, layer=None):
        """One picture per visible clip: thumbnails or sound, rounded corners, name, selection."""
        c, px, height = self.line, self.px, row.height
        x1 = round(self.x(a))
        x2 = max(x1 + 2, round(self.x(b)) - gap)
        if x2 < left or x1 > right:
            return
        chosen = self.selection in (('layer', layer.id) if layer else ('clip', clip.id),)
        # Parts far outside the view are left out; the overlap hides the cut-off corners.
        v1, v2 = max(x1, round(left) - px(20)), min(x2, round(right) + px(20))
        size = max(2, v2 - v1), height
        sound = row.kind == 'audio'
        tiles = []
        if not sound:
            width = max(px(8), round(height * clip.media.width / clip.media.height))
            span = width / self.pps * clip.speed
            grid = 2.0 ** math.floor(math.log2(span))  # Neighbouring zoom levels share thumbnails.
            for i in range((v1 - x1) // width, math.ceil((v2 - x1) / width)):
                key = clip.media.path, round(max(0.0, math.floor((clip.start + i * span) / grid) * grid), 4)
                if self.thumbs.get(key):
                    tiles.append((x1 + i * width - v1, key))
                elif key not in self.thumbs:
                    missing.append(key)
        hidden = bool(row.track and row.track.hidden)
        # Drawing hundreds of pieces takes a while, so a picture is reused until something in it changes.
        state = (core.replace(clip, id=0, gap=0.0), sound, muted, hidden, chosen, size, v1 - x1, x2 - v1, self.pps, tuple(tiles),
                 max(x1, round(left)) - v1, min(x2, round(right)) - v1, clip.media.path in self.sounds.peaks)
        ready = self.pictures.get(state)
        if not ready:
            ready = self.paint_clip(clip, row, x1, x2, v1, size, tiles, left, right, chosen, muted, hidden)
        self.drawn[state] = ready
        image, text, start, inset = ready
        c.create_image(v1, row.y, image=image, anchor='nw')
        if text:
            c.create_text(v1 + start + px(6), row.y + inset + px(19) / 2, anchor='w', fill='white', font=self.name_font, text=text)

    def paint_clip(self, clip, row, x1, x2, v1, size, tiles, left, right, chosen, muted, hidden):
        """(picture, name that fits, its position, its distance from the top)."""
        px, height, sound = self.px, size[1], row.kind == 'audio'
        picture = Image.new('RGB', size, '#26406e' if sound else '#2a303c')
        for x, key in tiles:
            image = self.thumbs[key]
            width = max(px(8), round(height * clip.media.width / clip.media.height))
            picture.paste(image if image.height == height else image.resize((width, height)), (x, 0))
        wave = self.waveform(clip, x1, v1, v1 + size[0], height - px(6)) if sound else None
        if wave:
            picture.paste('#7fb0ff', (0, px(3)), wave)
        if muted and sound or hidden:
            picture = Image.blend(picture, Image.new('RGB', size, ui.LANE), 0.65)
        radius = px(8 if height > px(50) else 6)
        result = Image.new('RGBA', size)
        result.paste(picture, (0, 0), ui.rounded(*size, radius, '#ffffff').getchannel('A'))
        silent = sound and (muted or not clip.volume)
        marks = ([speed_text(clip.speed)] if clip.speed != 1 else []) + (['静音'] if silent else []) + (['已裁剪'] if clip.crop else [])
        text = '  '.join([*marks, Path(clip.media.path).stem])
        # Recordings are mostly bright, so the name gets its own dark plate.
        start, limit = max(x1, round(left)) + px(14 if chosen else 6), min(x2, round(right)) - px(14 if chosen else 6)
        while text and self.name_font.measure(text) + px(12) > limit - start:
            text = text[:-2] + '…' if len(text) > 2 else ''
        inset = px(5 if height > px(50) else 3)
        if text:
            plate = ui.rounded(self.name_font.measure(text) + px(12), px(19), px(5), (16, 18, 24, 205))
            result.alpha_composite(plate, (start - v1, inset))
        if chosen:
            result.alpha_composite(ui.rounded(*size, radius, None, RED, px(2)))
            if x2 - x1 > px(40):  # Solid ends with a grip show where to drag.
                ends = Image.new('RGBA', size)
                draw = ImageDraw.Draw(ends)
                for a, b, x in ((x1, x1 + px(9), x1 + px(5)), (x2 - px(9), x2, x2 - px(5))):
                    draw.rectangle((a - v1, 0, b - v1 - 1, height), fill=RED)
                    draw.line((x - v1, height // 2 - px(8), x - v1, height // 2 + px(8)), fill='white', width=max(1, px(1.5)))
                ends.putalpha(ImageChops.multiply(ends.getchannel('A'), ui.rounded(*size, radius, '#ffffff').getchannel('A')))
                result.alpha_composite(ends)
        return ImageTk.PhotoImage(result, master=self.win), text, start - v1, inset

    def move_playhead(self, follow=False):
        c, x = self.line, self.x(self.t)
        if follow and self.project.duration:
            left, width = c.canvasx(0), c.winfo_width()
            if not left <= x <= left + width - self.px(8):
                c.xview_moveto(max(0, x - width * (0.1 if x > left else 0.5)) / max(1, getattr(self, 'region', width)))
                self.schedule_draw()
        top = c.canvasy(0)
        for tag in ('head_edge', 'head'):
            c.coords(tag, x, top + self.px(10), x, top + c.winfo_height())
        c.coords('head_top', x, top + self.px(3))

    def toggle_export_page(self):
        if self.page == 'export' and not self.export_cancel:
            self.show_page(None)
        else:
            self.stop()
            self.cancel_crop()
            self.show_page('export')

    def show_page(self, page):
        self.page = page
        self.build_panel()

    def cancel_export(self):
        if self.export_cancel:
            self.export_cancel.set()
            self.say('正在取消导出…')

    def choose_export(self):
        name = filedialog.asksaveasfilename(parent=self.win, title='导出视频', defaultextension='.mp4',
                                            filetypes=[('MP4 视频', '*.mp4')], initialfile=f'剪辑_{dt.datetime.now():%Y%m%d_%H%M%S}.mp4',
                                            initialdir=str(self.folder) if self.folder.is_dir() else str(Path.home()))
        if name:
            self.start_export(name)

    def hit(self, event):
        """(kind, id, part) under the pointer; kind 'add' stands for an empty track."""
        x, y, grip = self.line.canvasx(event.x), self.line.canvasy(event.y), self.px(7)
        row = next((row for row in self.rows if row.y <= y < row.y + row.height), None)
        if event.y <= self.ruler_h or not row:
            return None
        if row.kind == 'text':
            items = [('caption', cap.id, cap.start, cap.end) for cap in reversed(self.project.captions)
                     if self.caption_lanes.get(cap.id) == (y - row.y) // self.lane_h]
        elif row.kind == 'main':
            items = [('clip', clip.id, a, b) for clip, a, b in self.project.spans()]
        else:
            items = [('layer', layer.id, layer.at, layer.end) for layer in self.project.layers if row.track and layer.track == row.track.id]
        for kind, ident, a, b in items:
            x1, x2 = self.x(a), self.x(b)
            if row.kind == 'main' and self.project.clip(ident).gap and self.x(a - self.project.clip(ident).gap) <= x < x1:
                return 'gap', ident, 'body'
            if x1 <= x < x2:
                near = min(grip, (x2 - x1) / 4)
                return kind, ident, 'start' if x < x1 + near else 'end' if x > x2 - near else 'body'
        if row.kind != 'main' and not row.track and not (row.kind == 'text' and self.project.captions):
            return 'add', row.kind, 'body'
        return None

    def line_hover(self, event):
        found = self.hit(event)
        self.line.configure(cursor='sb_h_double_arrow' if found and found[2] != 'body' else 'hand2' if found else '')

    def line_press(self, event):
        self.win.focus_set()
        self.stop()
        self.drag = None
        found = self.hit(event)
        if not found or found[0] in ('add', 'gap'):
            if found and found[0] == 'add' and event.x < self.px(230):  # Only the label itself is a button.
                self.add_caption() if found[1] == 'text' else self.choose_files(found[1])
                return
            if not self.project.duration:
                return
            if event.y > self.ruler_h:
                self.select(found[:2] if found and found[0] == 'gap' else None)
            self.drag = 'scrub', None
            self.seek(self.time_at(event))
            return
        kind, ident, part = found
        self.select((kind, ident))
        data = dict(id=ident, x=event.x, y=event.y, before=self.project, t=self.t, pps=self.pps, moved=False)
        if kind == 'layer':
            data['audio'] = self.project.layer(ident).kind == 'audio'
        self.drag = ('move' if part == 'body' else part) if kind == 'clip' else f'{kind}_{part}', data

    def snap(self, t, ident, *offsets):
        """Pull t to a nearby edge or the playhead; offsets are the parts of the item that may touch."""
        project = self.project
        points = [0.0, self.drag[1]['t'], *(b for _, _, b in project.spans()),
                  *(v for item in project.layers if item.id != ident for v in (item.at, item.end)),
                  *(v for cap in project.captions if cap.id != ident for v in (cap.start, cap.end))]
        distance, best = min((abs(point - offset - t), point - offset) for point in points for offset in offsets)
        return best if distance * self.pps < self.px(7) else t

    def drop_target(self, event, start, length, audio, ident):
        """Where an item dragged to the pointer would go: (time, track id, NEW or 'main'), or (index, 'insert' / 'append').
        'append' touches the clip before that index, 'insert' the one there.

        On the main track a clip goes to a free place as it is, and between clips when dropped on one."""
        y = self.line.canvasy(event.y)
        rows = [row for row in self.rows if row.kind == ('audio' if audio else 'video')]
        at = max(0.0, self.snap(start, ident, 0.0, length))
        if not audio and y >= self.clip_y - self.px(2):
            t, index = (self.line.canvasx(event.x) - self.pad) / self.pps, 0
            for clip, a, b in self.project.spans():
                index += clip.id != ident and t > (a + b) / 2
            if self.project.fits(at, length, ident):
                return at, 'main'
            others = [(a, b) for clip, a, b in self.project.spans() if clip.id != ident]
            nearer = index and (index == len(others) or t - others[index - 1][1] < others[index][0] - t)
            return index, 'append' if nearer else 'insert'
        row = min(rows, key=lambda row: abs(row.y + row.height / 2 - y))
        return at, row.track.id if row.track else core.NEW

    def line_drag(self, event):
        if not self.drag:
            return
        kind, data = self.drag
        if kind == 'scrub':
            self.seek(self.time_at(event))
            return
        if not data['moved'] and max(abs(event.x - data['x']), abs(event.y - data['y'])) < self.px(4):
            return
        data['moved'] = True
        before, ident = data['before'], data['id']
        delta = (event.x - data['x']) / data['pps']
        if kind in ('move', 'layer_body'):
            layer = before.layer(ident)
            start = layer.at if layer else next(a for c, a, _ in before.spans() if c.id == ident)
            data['drop'] = self.drop_target(event, start + delta, self.clip_of(ident).length, data.get('audio'), ident)
            self.schedule_draw()
            return
        t = data['t']
        if kind in ('start', 'end'):
            clip, a, b = next(span for span in before.spans() if span[0].id == ident)
            edge = self.snap((a if kind == 'start' else b) + delta, ident, 0.0)
            project = before.trim_edge(ident, **{kind: clip.start + (edge - a) * clip.speed})
            start = next(a for c, a, _ in project.spans() if c.id == ident)
            # Show the picture at the edge being trimmed.
            t = start if kind == 'start' else start + project.clip(ident).length - 0.5 / float(project.output_fps())
        elif kind in ('layer_start', 'layer_end'):
            layer = before.layer(ident)
            edge = self.snap((layer.at if kind == 'layer_start' else layer.end) + delta, ident, 0.0)
            project = before.trim_layer(ident, **{kind[6:]: layer.clip.start + (edge - layer.at) * layer.clip.speed})
            if not data['audio']:
                layer = project.layer(ident)
                t = layer.at if kind == 'layer_start' else layer.end - 0.5 / float(project.output_fps())
        else:
            cap = before.caption(ident)
            if kind == 'caption_body':
                start = max(0.0, min(cap.start + delta, before.duration - (cap.end - cap.start)))
                project = before.set_caption(ident, start=start, end=start + cap.end - cap.start)
            elif kind == 'caption_start':
                project = before.set_caption(ident, start=max(0.0, min(cap.start + delta, cap.end - 0.1)))
            else:
                project = before.set_caption(ident, end=min(before.duration, max(cap.end + delta, cap.start + 0.1)))
        # Bypass commit(): the zoom must hold still or the edge would run from the pointer.
        self.project, self.t = project, max(0.0, min(t, project.duration))
        self.update_note()
        self.show_time()
        self.schedule_draw()
        self.refresh()

    def settle(self):
        """End an unfinished drag before something else edits the project."""
        kind, data = self.drag or (None, None)
        if kind == 'crop':
            self.view_release(None)  # Also rejects a selection that is too small.
        self.drag = None
        if kind in ('start', 'end', 'layer_start', 'layer_end') or (kind or '').startswith('caption_'):
            result, self.project = self.project, data['before']
            self.commit(result)
        if kind:
            self.last_merge = None
            self.schedule_draw()

    def line_release(self, event):
        if not self.drag:
            return
        (kind, data), self.drag = self.drag, None
        if kind == 'scrub':
            return
        if not data['moved']:
            self.seek(self.time_at(event))
        elif kind in ('move', 'layer_body'):
            self.drop(kind, data['id'], *data['drop'])
        else:
            # Record the whole drag as one step.
            result, self.project = self.project, data['before']
            self.commit(result)
        self.schedule_draw()

    def drop(self, kind, ident, at, target):
        project = self.project
        if kind == 'move' and target == 'main':
            self.commit(project.place_clip(ident, at))
        elif kind == 'move' and target in ('insert', 'append'):
            if at == project.index(ident):
                return
            self.commit(project.move_clip(ident, at, target == 'append'))
        elif kind == 'move':
            project, ident = project.lift_clip(ident, at, target)
            self.commit(project)
            self.select(('layer', ident))
            layer = self.project.layer(ident)
            if not layer.at <= self.t < layer.end:
                self.seek(layer.at)
            return
        elif target in ('main', 'insert', 'append'):
            place = dict(start=at) if target == 'main' else dict(index=at, after=target == 'append')
            project, ident = project.lower_layer(ident, **place)
            self.commit(project)
            self.select(('clip', ident))
        else:
            layer = project.layer(ident)
            if target == core.NEW and not project.mates(layer):
                target = layer.track
            self.commit(project.set_layer(ident, at=at, track=target))
            return
        self.seek(next(a for c, a, _ in self.project.spans() if c.id == ident))

    # Export ----------------------------------------------------------------------
    def start_export(self, name):
        project, cancel, began = self.project, threading.Event(), time.monotonic()
        self.export_cancel, self.export_project, self.exported = cancel, project, None
        self.export_value, self.export_note = 0.0, '正在准备…'
        self.export_button.set(text='导出中')
        self.say('')
        self.show_page('export')
        last = [0.0]

        def report(value):
            if value - last[0] > 0.004 or value == 1.0:
                last[0] = value
                self.events.put(('progress', value, began))

        def worker():
            try:
                self.events.put(('export', core.export(project, name, report, cancel), None))
            except Exception as exc:
                self.events.put(('export', None, exc))
        # Not a daemon: closing the app must still stop FFmpeg and clean up.
        self.export_thread = threading.Thread(target=worker, daemon=False)
        self.export_thread.start()
        self.update_controls()

    def show_progress(self, value, began):
        if not self.export_cancel or self.export_cancel.is_set():
            return
        left = (time.monotonic() - began) * (1 - value) / max(value, 0.01)
        self.export_value = value
        self.export_note = f'{value:.0%}' + (f'  ·  约剩 {clock(left, False)}' if value > 0.05 else '')
        self.export_button.set(text=f'导出中 {value:.0%}')
        if self.progress:
            self.progress.state(value=value)
            self.progress_note.configure(text=self.export_note)

    def export_done(self, path, error):
        self.export_cancel = None
        self.export_button.set(text='导出')
        if path:
            self.exported = path
            if self.project == self.export_project:
                self.dirty = False
            self.say(f'已导出 {path.name}', 6)
        elif isinstance(error, core.ExportCancelled):
            self.say('已取消导出', 4)
        if self.page == 'export':
            self.build_panel()
        self.update_controls()
        if error and not isinstance(error, core.ExportCancelled):
            messagebox.showerror('导出失败', f'{error}\n\n原文件没有改动。', parent=self.win)

    def open_folder(self):
        try:
            os.startfile(str(self.exported.parent))
        except OSError as exc:
            messagebox.showerror('无法打开文件夹', str(exc), parent=self.win)

    # Closing ---------------------------------------------------------------------
    def lift(self):
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()

    def close(self):
        """Ask before losing work. Returns whether the window is gone."""
        if self.closed:
            return True
        self.stop()
        if self.export_cancel:
            if not messagebox.askyesno('正在导出', '取消导出并关闭剪辑窗口？', parent=self.win):
                return False
        elif self.dirty and (self.project.clips or self.project.layers):
            if not messagebox.askyesno('还没有导出', '当前剪辑还没有导出，关闭后会丢失。确定关闭？', parent=self.win):
                return False
        self.shutdown()
        return True

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        self.stop()
        if self.export_cancel:
            self.export_cancel.set()
        for worker in (self.frames, self.thumbnails, self.sounds):
            worker.close()
        self.win.destroy()
        if self.on_close:
            self.on_close()
