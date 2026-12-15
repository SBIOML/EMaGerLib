#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Screen-guided training with a tempo: contract / rest following a square signal (PWM) that scrolls on screen.

How it works:
- Choose the gesture, the contraction time ("High"), the rest time ("Rest") and the number of contractions
  ("Reps"), then press Start (or SPACE).
- The square signal scrolls from right to left towards the white "NOW" line: when the signal under the line is
  high, CONTRACT (hold the gesture); when it is low, REST. The coming contractions are visible on the right, so
  you can anticipate them. The big banner and the countdown say the same thing.
- Your EMG (cyan, mean over the electrodes, scaled so a contraction is about 1) is drawn behind the line, so you
  see whether you follow the signal. Untick "Show my EMG" to hide it.
- Sequence: Rest, then Reps x (High, Rest). The whole sequence is recorded as one long file.
- At the end the file is saved and the settings can be changed for the next sequence. STOP (or Esc) cancels the
  sequence: nothing is saved.

Saved data (folder = the session folder of the config + "_tempo", e.g. subject001/session000_tempo):
    C_<class>_R_<rep>_high<H>s_rest<R>s_reps<N>_<modality>.csv     e.g. C_1_R_0_high3s_rest2s_reps10_emg.csv
- <class>: same class numbers as SGT (class_map of the session's collection_details.json, or the order of the
  gesture pictures in MEDIA_PATH, like libEMG)
- <rep>: 0 for the first sequence of a gesture, then 1, 2, ... (next free number in the folder)
- The _emg.csv file has one extra LAST column: the PWM shown on screen when each sample arrived
  (1 = contract, 0 = rest). The _imu / _sample_id files are saved as by libEMG.
- collection_details.json lists every sequence (gesture, rep, settings, duration, samples), plus the class map,
  notch frequency, arm and sampling rate.

Notch frequency and arm come from the config (NOTCH_FREQ, ARM) and can be corrected in the window.

Keys: SPACE start, Esc stop.
"""

import gc
import json
import logging
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import signal

# Import libemg (and its transitive torch dep) BEFORE any Qt binding.
# On Windows, loading torch after a Qt binding produces WinError 1114.
from libemg.data_handler import OnlineDataHandler

from emagerlib.config.load_config import load_config
from emagerlib.utils.arg_parser import create_parser, setup_logging, save_config_if_requested
from emagerlib.utils.streamer_utils import get_emager_streamer
from emagerlib.utils.recording_setup import recording_setup_from_config

from PyQt5 import QtWidgets, QtCore, QtGui
from emagerlib.utils.qt_app import make_qt_app
import pyqtgraph as pg

# Default configuration path
DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "config_examples" / "base_config_example.py"

# -----------------------------
# Settings
# -----------------------------
TEMPO_SUFFIX = "_tempo"     # data folder = session folder + this
DEFAULT_HIGH_S = 3.0        # contraction time when the window opens (s)
DEFAULT_REST_S = 3.0        # rest time when the window opens (s)
DEFAULT_REPS = 10           # contractions per sequence when the window opens
PAST_S = 3.0                # seconds of signal shown left of the NOW line
FUTURE_S = 7.0              # seconds of signal shown right of the NOW line (coming contractions)
FPS = 60                    # display / recording poll rate (Hz)
ENVELOPE_WINDOW_S = 0.2     # RMS window of the EMG trace (s)
ENVELOPE_PAD_S = 0.1        # extra samples to settle the filters (s)
EMG_SCALE_S = 10.0          # the EMG trace is scaled by its strongest value over this time (s)
PICTURE_SIZE = 320          # gesture picture (pixels)

CONTRACT_COLOR = (245, 130, 48)    # orange
REST_COLOR = (70, 110, 160)        # blue-grey
EMG_COLOR = (0, 200, 255)          # cyan

PICTURE_EXTENSIONS = (".gif", ".png", ".mp4", "jpg")
TEMPO_FILE = re.compile(r"^C_(\d+)_R_(\d+)_")

logger = logging.getLogger(__name__)


# -----------------------------
# Sequence, classes and files
# -----------------------------
def pwm_schedule(high_s, rest_s, reps):
    """Segments (start, end, level) of the sequence: Rest, then reps x (High, Rest). Level 1 = contract."""
    segments, t = [(0.0, rest_s, 0)], rest_s
    for _ in range(reps):
        segments += [(t, t + high_s, 1), (t + high_s, t + high_s + rest_s, 0)]
        t += high_s + rest_s
    return segments


def pwm_at(segments, t):
    for start, end, level in segments:
        if start <= t < end:
            return level
    return 0


def step_curve(segments, a, b):
    """x, y points of the square signal between times a and b."""
    x, y = [], []
    for start, end, level in segments:
        lo, hi = max(start, a), min(end, b)
        if lo < hi:
            x += [lo, hi]
            y += [level, level]
    return np.array(x), np.array(y)


def gesture_classes(session_folder, media_folder):
    """{gesture name: class number}, the same numbers as SGT: the class_map of the session's
    collection_details.json if there is one, else the order of the gesture pictures in MEDIA_PATH (libEMG's rule)."""
    details = Path(session_folder) / "collection_details.json"
    if details.exists():
        try:
            class_map = json.loads(details.read_text())["class_map"]
            logger.info(f"Class numbers from {details}")
            return {name: int(c) for c, name in sorted(class_map.items(), key=lambda kv: int(kv[0]))}
        except (OSError, ValueError, KeyError) as error:
            logger.warning(f"Could not read the class map of {details}: {error}")
    if Path(media_folder).is_dir():
        files = [f for f in sorted(os.listdir(media_folder)) if f.endswith(PICTURE_EXTENSIONS)]
        logger.info(f"Class numbers from the order of the pictures in {media_folder}")
        return {Path(f).stem: i for i, f in enumerate(files)}
    return {}


def picture_path(media_folder, name):
    for extension in (".png", ".jpg", ".gif"):
        path = Path(media_folder) / f"{name}{extension}"
        if path.exists():
            return path
    return None


def number(value):
    return f"{value:g}"


def file_stem(class_id, rep, high_s, rest_s, reps):
    return f"C_{class_id}_R_{rep}_high{number(high_s)}s_rest{number(rest_s)}s_reps{reps}"


def next_rep(folder, class_id):
    """First rep number not used yet by this class in the folder."""
    used = {int(m.group(2)) for f in os.listdir(folder)
            if (m := TEMPO_FILE.match(f)) and int(m.group(1)) == class_id}
    return max(used) + 1 if used else 0


def log_recording(folder, info, entry):
    """Add a sequence to collection_details.json (created with `info` the first time)."""
    path = Path(folder) / "collection_details.json"
    details = {}
    if path.exists():
        try:
            details = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            logger.warning(f"Could not read {path} ({error}): a new one is written.")
    for key, value in info.items():
        if key in details and details[key] != value and key in ("notch_freq", "arm"):
            logger.warning(f"{key} was {details[key]} in earlier sequences of this folder, now {value}.")
        details[key] = value
    details["recordings"] = details.get("recordings", []) + [entry]
    path.write_text(json.dumps(details, indent=1))


# -----------------------------
# Recording
# -----------------------------
class TempoRecorder:
    """New samples of every modality since start(), each block tagged with the PWM shown when it arrived."""

    def __init__(self, odh):
        self.odh = odh

    def start(self, clock):
        """Start recording; returns the start time (clock()) taken right after the stream is reset."""
        gc.collect()   # a garbage-collection pause between the reset and the start time would shift the PWM
        self.odh.reset()
        t0 = clock()
        self.blocks = {mod: [] for mod in self.odh.modalities}
        self.levels = {mod: [] for mod in self.odh.modalities}
        self.counts = {mod: 0 for mod in self.odh.modalities}
        self.lost = 0
        self.last_t = 0.0
        return t0

    def poll(self, t, segments):
        """Read the new samples and tag each with the PWM at its time. The samples that arrived since the last
        read are spread evenly between the two reads, so a slow screen refresh does not shift the PWM edges.
        Returns the new EMG samples (oldest first)."""
        vals, count = self.odh.get_data(filter=False)
        new_emg = None
        for mod in self.blocks:
            new = int(count[mod][0][0]) - self.counts[mod]
            if new <= 0:
                continue
            available = len(vals[mod])
            if new > available:   # more samples than the shared buffer holds: the oldest ones are lost
                self.lost += new - available
                new = available
            block = np.asarray(vals[mod][:new])[::-1]   # shared memory holds the newest sample first
            times = self.last_t + (t - self.last_t) * np.arange(1, len(block) + 1) / len(block)
            self.blocks[mod].append(block)
            self.levels[mod].append(np.array([pwm_at(segments, x) for x in times], dtype=int))
            self.counts[mod] = int(count[mod][0][0])
            if mod == "emg":
                new_emg = block
        self.last_t = t
        return new_emg

    def n_samples(self, mod="emg"):
        return sum(len(b) for b in self.blocks.get(mod, []))

    def save(self, folder, stem):
        """One CSV per modality; the EMG file gets the PWM as last column. Returns the files written."""
        written = []
        for mod, blocks in self.blocks.items():
            if not blocks:
                logger.warning(f"No {mod} sample received: no _{mod}.csv file.")
                continue
            data = np.vstack(blocks)
            if mod == "emg":
                data = np.column_stack([data, np.concatenate(self.levels[mod])])
            path = Path(folder) / f"{stem}_{mod}.csv"
            whole = np.all(np.mod(data, 1) == 0)   # integers (ADC counts, IMU, sample ids) written without ".0"
            np.savetxt(path, data, delimiter=",", fmt="%d" if whole else "%.10g")
            written.append(path)
        return written


def make_filter(fs, notch_freq):
    sos = signal.butter(4, [20, min(450, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    if notch_freq:
        b, a = signal.iirnotch(notch_freq, 30, fs)
        sos = np.vstack([sos, signal.tf2sos(b, a)])
    return sos


# -----------------------------
# Window
# -----------------------------
class TempoWindow(QtWidgets.QMainWindow):
    def __init__(self, odh, fs, folder, classes, media_folder, notch_freq, arm, config_notch, config_arm):
        super().__init__()
        self.recorder = TempoRecorder(odh)
        self.fs = fs
        self.folder = Path(folder)
        self.classes = classes
        self.media_folder = media_folder
        self.config_notch, self.config_arm = config_notch, config_arm
        self.running = False
        self.segments = pwm_schedule(DEFAULT_HIGH_S, DEFAULT_REST_S, DEFAULT_REPS)
        self.clock = time.perf_counter
        self.t0 = 0.0
        self.recent_emg = deque()
        self.envelope_t, self.envelope_v = deque(), deque()
        self.envelope_scale = None
        self.rms_len = int(ENVELOPE_WINDOW_S * fs)
        self.window_len = self.rms_len + int(ENVELOPE_PAD_S * fs)

        self._build_ui(notch_freq, arm)
        self.on_settings_changed()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(1000 / FPS))
        self.timer.timeout.connect(self.update_frame)

        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self, activated=self.start)
        QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self, activated=self.stop)

    # ----- UI -----
    def _build_ui(self, notch_freq, arm):
        self.setWindowTitle("SGT tempo")
        self.resize(1400, 820)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        controls = QtWidgets.QHBoxLayout()
        self.gesture = QtWidgets.QComboBox()
        for name, class_id in self.classes.items():
            self.gesture.addItem(f"{name}  (C_{class_id})", name)
        self.high = self.spin(DEFAULT_HIGH_S, 0.5, 60, " s")
        self.rest = self.spin(DEFAULT_REST_S, 0.5, 60, " s")
        self.reps = QtWidgets.QSpinBox()
        self.reps.setRange(1, 200)
        self.reps.setValue(DEFAULT_REPS)
        self.notch = QtWidgets.QComboBox()
        self.notch.addItems(["", "50", "60"])
        self.notch.setCurrentText(str(notch_freq) if notch_freq else "")
        self.arm = QtWidgets.QComboBox()
        self.arm.addItems(["", "left", "right"])
        self.arm.setCurrentText(arm or "")
        for label, widget in (("Gesture", self.gesture), ("High", self.high), ("Rest", self.rest),
                              ("Reps", self.reps), ("Notch (Hz)", self.notch), ("Arm", self.arm)):
            controls.addWidget(QtWidgets.QLabel(label))
            controls.addWidget(widget)
            controls.addSpacing(10)
        self.total_label = QtWidgets.QLabel()
        controls.addWidget(self.total_label)
        controls.addStretch(1)
        self.show_emg = QtWidgets.QCheckBox("Show my EMG")
        self.show_emg.setChecked(True)
        controls.addWidget(self.show_emg)
        self.start_button = QtWidgets.QPushButton("Start  [Space]")
        self.stop_button = QtWidgets.QPushButton("STOP  [Esc]")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        for button in (self.start_button, self.stop_button):
            button.setMinimumHeight(34)
            button.setMinimumWidth(130)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.settings = [self.gesture, self.high, self.rest, self.reps, self.notch, self.arm]
        for widget in (self.high, self.rest, self.reps):
            widget.valueChanged.connect(self.on_settings_changed)
        self.gesture.currentIndexChanged.connect(self.on_settings_changed)

        body = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        self.picture = QtWidgets.QLabel()
        self.picture.setFixedSize(PICTURE_SIZE, PICTURE_SIZE)
        self.picture.setAlignment(QtCore.Qt.AlignCenter)
        self.gesture_name = QtWidgets.QLabel()
        self.gesture_name.setAlignment(QtCore.Qt.AlignCenter)
        font = self.gesture_name.font()
        font.setPointSize(16)
        self.gesture_name.setFont(font)
        left.addWidget(self.picture)
        left.addWidget(self.gesture_name)
        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setAlignment(QtCore.Qt.AlignCenter)
        font.setPointSize(13)
        self.progress_label.setFont(font)
        left.addWidget(self.progress_label)
        left.addStretch(1)
        body.addLayout(left)

        right = QtWidgets.QVBoxLayout()
        self.banner = QtWidgets.QLabel()
        self.banner.setAlignment(QtCore.Qt.AlignCenter)
        self.banner.setMinimumHeight(110)
        font = self.banner.font()
        font.setPointSize(40)
        font.setBold(True)
        self.banner.setFont(font)
        self.countdown = QtWidgets.QLabel()
        self.countdown.setAlignment(QtCore.Qt.AlignCenter)
        font = self.countdown.font()
        font.setPointSize(16)
        self.countdown.setFont(font)
        self.phase_bar = QtWidgets.QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setTextVisible(False)
        self.phase_bar.setFixedHeight(14)
        right.addWidget(self.banner)
        right.addWidget(self.countdown)
        right.addWidget(self.phase_bar)

        self.plot = pg.PlotWidget()
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.setYRange(-0.15, 1.6, padding=0)
        self.plot.setXRange(-PAST_S, FUTURE_S, padding=0)
        self.plot.getAxis("left").setTicks([[(0, "REST"), (1, "CONTRACT")]])
        self.plot.getAxis("left").setWidth(90)
        self.plot.setLabel("bottom", "Time from now (s)")
        self.plot.showGrid(x=True, y=False, alpha=0.2)
        self.future_curve = pg.PlotCurveItem(pen=pg.mkPen(CONTRACT_COLOR, width=4), fillLevel=0,
                                             brush=pg.mkBrush(*CONTRACT_COLOR, 70))
        self.past_curve = pg.PlotCurveItem(pen=pg.mkPen((150, 150, 150), width=3), fillLevel=0,
                                           brush=pg.mkBrush(150, 150, 150, 35))
        self.emg_curve = pg.PlotCurveItem(pen=pg.mkPen(EMG_COLOR, width=2))
        self.plot.addItem(self.past_curve)
        self.plot.addItem(self.future_curve)
        self.plot.addItem(self.emg_curve)
        self.now_line = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("w", width=4))
        self.plot.addItem(self.now_line)
        self.now_text = pg.TextItem("NOW", color="w", anchor=(0.5, 0))
        self.now_text.setFont(QtGui.QFont("", 14, QtGui.QFont.Bold))
        self.now_text.setPos(0, 1.58)
        self.plot.addItem(self.now_text)
        self.now_marker = pg.ScatterPlotItem(size=22, pen=pg.mkPen("w", width=2))
        self.plot.addItem(self.now_marker)
        right.addWidget(self.plot, 1)
        body.addLayout(right, 1)
        layout.addLayout(body, 1)

        self.status = QtWidgets.QLabel()
        layout.addWidget(self.status)
        self.set_status(f"Saving in {self.folder}")

    def spin(self, value, low, high, suffix):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(low, high)
        box.setSingleStep(0.5)
        box.setDecimals(1)
        box.setValue(value)
        box.setSuffix(suffix)
        return box

    def set_status(self, text):
        self.status.setText(text)
        logger.info(text)

    def set_banner(self, text, color):
        self.banner.setText(text)
        r, g, b = color
        self.banner.setStyleSheet(f"background-color: rgb({r},{g},{b}); color: white; border-radius: 10px;")

    # ----- Settings -----
    def gesture_name_now(self):
        return self.gesture.currentData()

    def on_settings_changed(self, *_):
        self.segments = pwm_schedule(self.high.value(), self.rest.value(), self.reps.value())
        total = self.segments[-1][1]
        self.total_label.setText(f"Sequence: {int(total // 60)}:{total % 60:04.1f}")
        name = self.gesture_name_now()
        if name is not None:
            path = picture_path(self.media_folder, name)
            pixmap = QtGui.QPixmap(str(path)) if path else QtGui.QPixmap()
            if pixmap.isNull():
                self.picture.setText("(no picture)")
            else:
                self.picture.setPixmap(pixmap.scaled(PICTURE_SIZE, PICTURE_SIZE, QtCore.Qt.KeepAspectRatio,
                                                     QtCore.Qt.SmoothTransformation))
            self.gesture_name.setText(name.replace("_", " "))
        if not self.running:
            self.set_banner("READY", (90, 90, 90))
            self.countdown.setText(f"Press Start (Space): {self.reps.value()} contractions of "
                                   f"{number(self.high.value())} s, {number(self.rest.value())} s rest")
            self.progress_label.setText("")
            self.phase_bar.setValue(0)
            self.emg_curve.setData([], [])
            self.draw_signal(0.0)

    # ----- Sequence -----
    def start(self):
        if self.running:
            return
        if not self.gesture_name_now():
            self.set_status("No gesture: check MEDIA_PATH in the config (or run SGT once for this session).")
            return
        if not self.notch.currentText() or not self.arm.currentText():
            self.set_status("Choose the notch frequency and the arm before starting.")
            return
        for name, chosen, configured in (("Notch frequency", int(self.notch.currentText()), self.config_notch),
                                         ("Arm", self.arm.currentText(), self.config_arm)):
            if chosen != configured:
                logger.warning(f"{name} changed in the window: {chosen} (config: {configured}). Saved with the data.")
        self.on_settings_changed()
        self.sos = make_filter(self.fs, int(self.notch.currentText()))
        self.recent_emg.clear()
        self.envelope_t.clear()
        self.envelope_v.clear()
        self.envelope_scale = None
        self.running = True
        for widget in self.settings:
            widget.setEnabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.set_status(f"Recording {self.gesture_name_now()}...")
        QtWidgets.QApplication.processEvents()   # draw the disabled controls now, not during the sequence
        self.started_at = datetime.now()
        self.t0 = self.recorder.start(self.clock)   # the recording and the clock start together
        self.timer.start()

    def stop(self):
        if not self.running:
            return
        self.finish()
        self.set_banner("STOPPED", (120, 60, 60))
        self.countdown.setText("Sequence cancelled: nothing saved. Change the settings if needed and press Start.")
        self.set_status("Sequence stopped: recording discarded.")

    def finish(self):
        self.timer.stop()
        self.running = False
        for widget in self.settings:
            widget.setEnabled(True)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def update_frame(self):
        t = self.clock() - self.t0
        total = self.segments[-1][1]
        level = pwm_at(self.segments, t)
        new_emg = self.recorder.poll(t, self.segments)
        if new_emg is not None and len(new_emg):
            self.add_envelope(t, new_emg)
        if t >= total:
            self.save()
            return
        self.draw_signal(t)
        self.draw_state(t, level)

    def add_envelope(self, t, block):
        self.recent_emg.append(block)
        while sum(len(b) for b in self.recent_emg) - len(self.recent_emg[0]) >= self.window_len:
            self.recent_emg.popleft()
        window = np.vstack(self.recent_emg)[-self.window_len:].astype(np.float64)
        if len(window) < self.window_len:
            return
        filtered = signal.sosfilt(self.sos, window - window.mean(axis=0), axis=0)[-self.rms_len:]
        value = float(np.mean(np.sqrt(np.mean(filtered ** 2, axis=0))))
        self.envelope_t.append(t)
        self.envelope_v.append(value)
        while self.envelope_t and self.envelope_t[0] < t - EMG_SCALE_S:
            self.envelope_t.popleft()
            self.envelope_v.popleft()
        # The strongest value of the last EMG_SCALE_S seconds is drawn on the CONTRACT level
        self.envelope_scale = max(self.envelope_v)

    def draw_signal(self, t):
        x, y = step_curve(self.segments, t, t + FUTURE_S)
        self.future_curve.setData(x - t, y)
        x, y = step_curve(self.segments, t - PAST_S, t)
        self.past_curve.setData(x - t, y)
        level = pwm_at(self.segments, t)
        color = CONTRACT_COLOR if level else REST_COLOR
        self.now_marker.setData([0], [level], brush=pg.mkBrush(*color))
        if self.running and self.show_emg.isChecked() and self.envelope_t and self.envelope_scale:
            times = np.array(self.envelope_t) - t
            shown = times >= -PAST_S
            self.emg_curve.setData(times[shown], np.array(self.envelope_v)[shown] / max(self.envelope_scale, 1e-9))
        else:
            self.emg_curve.setData([], [])

    def draw_state(self, t, level):
        start, end = next((s, e) for s, e, _ in self.segments if s <= t < e)
        remaining = end - t
        name = self.gesture_name_now().replace("_", " ")
        done = sum(1 for s, e, l in self.segments if l == 1 and e <= t)
        reps = self.reps.value()
        if level:
            self.set_banner(f"CONTRACT  -  {name}", CONTRACT_COLOR)
            self.countdown.setText(f"Hold {remaining:.1f} s")
            self.progress_label.setText(f"Contraction {done + 1} of {reps}")
        else:
            self.set_banner("REST", REST_COLOR)
            self.countdown.setText(f"Contract in {remaining:.1f} s" if done < reps else
                                   f"Last rest: {remaining:.1f} s")
            self.progress_label.setText(f"{done} of {reps} contractions done")
        self.phase_bar.setValue(int(1000 * (t - start) / max(end - start, 1e-9)))

    def save(self):
        self.finish()
        name =self.gesture_name_now()
        class_id = self.classes[name]
        high, rest, reps = self.high.value(), self.rest.value(), self.reps.value()
        self.folder.mkdir(parents=True, exist_ok=True)
        rep = next_rep(self.folder, class_id)
        stem = file_stem(class_id, rep, high, rest, reps)
        written = self.recorder.save(self.folder, stem)
        n = self.recorder.n_samples("emg")
        total = self.segments[-1][1]
        notch, arm = int(self.notch.currentText()), self.arm.currentText()
        info = {"class_map": {str(c): g for g, c in self.classes.items()}, "notch_freq": notch, "arm": arm,
                "sampling_rate": self.fs,
                "pwm_column": "last column of each _emg.csv: PWM shown on screen (1 = contract, 0 = rest)",
                "sequence": "rest, then reps x (high, rest)"}
        entry = {"file": stem, "class": class_id, "gesture": name, "rep": rep, "high_s": high, "rest_s": rest,
                 "reps": reps, "time": self.started_at.isoformat(), "duration_s": total, "emg_samples": n,
                 "expected_samples": int(round(total * self.fs)), "lost_samples": self.recorder.lost}
        log_recording(self.folder, info, entry)
        self.draw_signal(total)
        self.set_banner("DONE", (60, 140, 75))
        received = n / self.fs
        warning = ""
        if received < 0.95 * total or self.recorder.lost:
            warning = f"  WARNING: {received:.1f} s of EMG for a {total:.1f} s sequence"
            if self.recorder.lost:
                warning += f", {self.recorder.lost} samples lost"
        self.countdown.setText(f"Saved {stem}. Change the settings if needed and press Start for the next one.")
        self.progress_label.setText(f"{reps} of {reps} contractions done")
        self.set_status(f"Saved {len(written)} files in {self.folder}: {stem}_*.csv  ({n} EMG samples, "
                        f"{received:.1f} s){warning}")

    def closeEvent(self, event):
        if self.running:
            self.stop()
        super().closeEvent(event)


# -----------------------------
# Main
# -----------------------------
def parse_args(argv=None):
    parser = create_parser(
        description="Screen-guided training with a tempo (contract / rest square signal)",
        default_config=str(DEFAULT_CONFIG)
    )
    return parser.parse_args(argv)


def setup_runtime(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(args, cfg, script_name="SGT_tempo")
    save_config_if_requested(args, cfg, script_name="SGT_tempo")
    return args, cfg


def main(argv=None):
    _, cfg = setup_runtime(argv)
    session_folder = Path(str(cfg.DATAFOLDER))
    folder = session_folder.with_name(session_folder.name + TEMPO_SUFFIX)
    media_folder = Path(str(cfg.MEDIA_PATH))
    classes = gesture_classes(session_folder, media_folder)
    if not classes:
        logger.warning(f"No gesture found ({session_folder}/collection_details.json or pictures in {media_folder}).")
    notch_freq, arm = recording_setup_from_config(cfg)   # None if missing: chosen in the window

    p, smi = get_emager_streamer(cfg.EMAGER_VERSION)
    logger.info(f"Streamer created: process: {p}, smi : {smi}")
    odh = OnlineDataHandler(shared_memory_items=smi)
    logger.info("Data handler created")

    app = make_qt_app()
    win = TempoWindow(odh, fs=cfg.SAMPLING, folder=folder, classes=classes, media_folder=media_folder,
                      notch_freq=notch_freq, arm=arm, config_notch=notch_freq, config_arm=arm)
    win.show()
    app.exec_()

    try:
        p.stop()
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
