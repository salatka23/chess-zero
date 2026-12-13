"""Launch a local game with python -m azchess.play."""

import argparse
import logging
from pathlib import Path
from queue import Queue
from threading import Event

import chess

# Load PyTorch's Windows libraries before Qt initializes its own DLLs.
from .network import configure_device

# isort: split
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QShortcut
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .board import Board, piece_icon
from .chess_state import Position
from .player import think
from .search import NetworkEvaluator, resolve_backend, search
from .training import load_checkpoint, restore_model

STYLE = """
QWidget { color: #eef2f1; font-family: "Segoe UI"; font-size: 15px; }
QMainWindow, QDialog { background: #111719; }
QFrame#panel { background: #1b2326; border: 1px solid #2a3538; border-radius: 16px; }
QLabel#heading { font-size: 25px; font-weight: 650; }
QLabel#name { font-size: 17px; font-weight: 600; }
QLabel#caption { color: #a7b6b8; font-size: 13px; }
QLabel#section { color: #a7b6b8; font-weight: 600; font-size: 12px; letter-spacing: 1px; }
QLabel#tag { font-size: 13px; font-weight: 600; color: #a1e4c3; }
QPushButton { background: #293437; border: 1px solid #364245; padding: 8px 7px;
              border-radius: 8px; font-weight: 600; min-height: 21px; }
QPushButton:hover { background: #344447; }
QPushButton:pressed { background: #3c5254; }
QPushButton:disabled { color: #79888b; background: #232c2e; border-color: #303b3e; }
QPushButton:checked { color: #aff2cd; border-color: #8dd9b1; background: #213e35; }
QPushButton#primary { color: #10251c; background: #a1e4c3; border: 0; min-height: 29px; }
QPushButton#primary:hover { background: #b7efd4; }
QPushButton#primary:pressed { background: #87cba9; }
QProgressBar { background: #334143; border: none; border-radius: 2px; }
QProgressBar::chunk { background: #a1e4c3; border-radius: 2px; }
QFrame#line { background: #323d40; }
QTableWidget { background: #1b2326; border: none; outline: none; }
QTableWidget::item { border: 0; padding: 0px 5px; }
QScrollBar:vertical { width: 7px; background: #1b2326; }
QScrollBar::handle:vertical { background: #445457; border-radius: 3px; min-height: 24px; }
QScrollBar::sub-line:vertical, QScrollBar::add-line:vertical { height: 0; }
QMenu { background: #1b2326; padding: 6px; border: 1px solid #526868; }
QMenu::item { padding: 8px 20px; }
QMenu::item:selected { background: #344447; }
"""


class Engine(QThread):
    ready = Signal(str)
    update_search = Signal(object, object)
    played = Signal(object, object)
    failed = Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.jobs = Queue()

    def run(self):
        try:
            device = configure_device("auto")
            backend = resolve_backend("auto")
            data = load_checkpoint(self.path)
            evaluator = NetworkEvaluator(restore_model(data, device), cuda_graphs=device.type == "cuda")
            iteration = data["iteration"]
            del data
            # Warm the one-position graph before starting any move's time budget.
            search([Position()], evaluator, 4, backend=backend)
            self.ready.emit(f"Iteration {iteration}  ·  {device.type.upper()}")
            while (job := self.jobs.get()) is not None:
                token, board, seconds = job
                if token.is_set():
                    continue
                result = think(
                    board,
                    evaluator,
                    backend,
                    seconds,
                    token,
                    lambda info, current=token: self.update_search.emit(current, info),
                )
                if result and not token.is_set():
                    self.played.emit(token, result)
        except Exception as exc:
            logging.getLogger(__name__).exception("Chess engine stopped")
            self.failed.emit(str(exc))


def label(text="", name="caption"):
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


def button(text, fn=None, icon_path=""):
    widget = QPushButton(text)
    widget.setCursor(Qt.PointingHandCursor)
    if fn:
        widget.clicked.connect(fn)
    if icon_path:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
            f'<path d="{icon_path}" stroke="#e1e9e9" stroke-width="2" fill="none" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )
        pix = QPixmap(32, 32)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        QSvgRenderer(svg.encode()).render(p)
        p.end()
        widget.setIcon(QIcon(pix))
    return widget


class PlayerBar(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.avatar = QLabel()
        self.avatar.setFixedSize(34, 34)
        self.avatar.setAlignment(Qt.AlignCenter)
        self.name = label(name="name")
        self.info = label()
        self.status = label(name="tag")
        row.addWidget(self.avatar)
        row.addWidget(self.name)
        row.addWidget(self.info)
        row.addStretch()
        row.addWidget(self.status)

    def show_player(self, color, human, model, active):
        self.avatar.setStyleSheet("background: #809d93; border-radius: 8px")
        self.avatar.setPixmap(piece_icon(chess.Piece(chess.KING, color)).pixmap(29, 29))
        self.name.setText("You" if human else "AZ Chess")
        self.info.setText(chess.COLOR_NAMES[color].title() if human else model)
        self.status.setText("●  To move" if active else "")


class Arena(QWidget):
    def __init__(self):
        super().__init__()
        self.top = PlayerBar(self)
        self.board = Board(self)
        self.bottom = PlayerBar(self)
        self.setMinimumSize(440, 540)

    def resizeEvent(self, event):
        size = min(self.width(), self.height() - 100) // 8 * 8
        x, y = (self.width() - size) // 2, (self.height() - size) // 2
        self.board.setGeometry(x, y, size, size)
        self.top.setGeometry(x, y - 50, size, 40)
        self.bottom.setGeometry(x, y + size + 10, size, 40)


class Window(QMainWindow):
    def __init__(self, path):
        super().__init__()
        self.setWindowTitle("AZ Chess")
        self.setWindowIcon(piece_icon(chess.Piece(chess.KNIGHT, chess.WHITE)))
        self.position = Position()
        self.human = self.bottom = chess.WHITE
        self.job = None
        self.model = ""
        self.error = ""
        self.notation = []
        self.arena = Arena()
        self.arena.board.moved.connect(self.move)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(24)
        layout.addWidget(self.arena, 1)
        layout.addWidget(self.panel())
        height = min(836, self.screen().availableGeometry().height() - 90)
        self.resize(height + 244, height)
        for key, action in [
            ("Ctrl+Z", self.undo),
            ("Ctrl+N", self.new_game),
            ("F", self.flip),
            ("Esc", self.arena.board.clear_selection),
        ]:
            QShortcut(key, self, activated=action)
        self.engine = Engine(path)
        self.engine.ready.connect(self.loaded)
        self.engine.failed.connect(self.failed)
        self.engine.update_search.connect(self.progress)
        self.engine.played.connect(self.reply)
        self.refresh()
        self.engine.start()

    def panel(self):
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(304)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(21, 23, 21, 21)
        layout.setSpacing(12)
        self.heading = label(name="heading")
        self.subheading = label()
        self.subheading.setWordWrap(True)
        layout.addWidget(self.heading)
        layout.addWidget(self.subheading)
        layout.addSpacing(8)
        layout.addWidget(label("COMPUTER MOVE TIME", "section"))
        self.times = QButtonGroup(self)
        row = QHBoxLayout()
        row.setSpacing(6)
        for seconds in (1, 3, 5, 10):
            btn = button(f"{seconds} s")
            btn.setCheckable(True)
            self.times.addButton(btn, seconds)
            btn.setChecked(seconds == 5)
            row.addWidget(btn)
        layout.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(4)
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.stats = label("No search yet")
        layout.addWidget(self.stats)
        layout.addSpacing(4)
        line = QFrame()
        line.setObjectName("line")
        line.setFixedHeight(1)
        layout.addWidget(line)
        layout.addWidget(label("MOVES", "section"))
        self.moves = QTableWidget(0, 3)
        self.moves.setMinimumHeight(72)
        self.moves.setShowGrid(False)
        self.moves.setFocusPolicy(Qt.NoFocus)
        self.moves.setSelectionMode(QAbstractItemView.NoSelection)
        self.moves.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.moves.verticalHeader().hide()
        self.moves.horizontalHeader().hide()
        self.moves.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.moves.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.moves.setColumnWidth(0, 45)
        self.empty = label("No moves yet")
        self.empty.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        layout.addWidget(self.empty, 1)
        layout.addWidget(self.moves, 1)
        controls = QHBoxLayout()
        self.undo_btn = button(" Undo", self.undo, "M9 5 L3 11 L9 17 M3 11 H15 Q21 11 21 17 V19")
        controls.addWidget(self.undo_btn)
        controls.addWidget(button(" Flip", self.flip, "M4 8 H20 L16 4 M20 16 H4 L8 20"))
        layout.addLayout(controls)
        new = button("New game", self.new_game)
        new.setObjectName("primary")
        layout.addWidget(new)
        return panel

    def loaded(self, model):
        self.model = model
        self.setWindowTitle(f"AZ Chess  —  {model}")
        self.refresh()

    def failed(self, message):
        self.setWindowTitle("AZ Chess  —  Engine stopped")
        self.job = None
        self.error = message
        self.refresh()

    def cancel(self):
        if self.job:
            self.job.set()
            self.job = None
        self.stats.setText("No search yet")
        self.bar.setValue(0)

    def progress(self, token, info):
        if token is self.job:
            self.stats.setText(f"{info.simulations:,} simulations   ·   {info.elapsed:.1f} s")
            self.bar.setValue(round(1000 * min(info.elapsed / self.budget, 1)))

    def reply(self, token, info):
        if token is self.job:
            self.progress(token, info)
            self.job = None
            self.move(info.move)

    def move(self, move):
        b = self.position.board
        if move not in b.legal_moves:
            self.failed("The engine returned an illegal move.")
            return
        self.notation.append(b.san(move))
        self.position.push(move)
        self.history()
        self.refresh()

    def history(self):
        self.moves.setRowCount((len(self.notation) + 1) // 2)
        self.moves.clearContents()
        for i, san in enumerate(self.notation):
            row = i // 2
            if i % 2 == 0:
                number = QTableWidgetItem(f"{row + 1}.")
                number.setForeground(QColor("#93a3a5"))
                self.moves.setItem(row, 0, number)
            item = QTableWidgetItem(san)
            if i == len(self.notation) - 1:
                item.setBackground(QColor("#28463c"))
                item.setForeground(QColor("#adf2ce"))
            self.moves.setItem(row, 1 + i % 2, item)
        self.moves.setVisible(bool(self.notation))
        self.empty.setVisible(not self.notation)
        self.moves.scrollToBottom()

    def refresh(self):
        b = self.position.board
        outcome = self.position.outcome()
        active = bool(self.model and not self.error and not outcome)
        human_turn = b.turn == self.human
        if self.error:
            title, detail = "Engine stopped", self.error
        elif not self.model:
            title, detail = "Getting ready…", "Loading the local chess model."
        elif outcome:
            title = (
                "Draw"
                if outcome.winner is None
                else ("You won" if outcome.winner == self.human else "AZ Chess won")
            )
            detail = outcome.termination.name.replace("_", " ").capitalize() + "  ·  " + outcome.result()
        elif human_turn:
            title = "You're in check" if b.is_check() else "Your move"
            detail = (
                "Click or drag a piece to move."
                if not self.notation
                else f"AZ Chess played {self.notation[-1]}."
            )
        else:
            title = "Thinking…"
            detail = f"Searching for {chess.COLOR_NAMES[b.turn].title()}."
            if not self.job:
                self.budget = self.times.checkedId()
                self.job = Event()
                self.stats.setText("Starting search…")
                self.bar.setValue(0)
                self.engine.jobs.put((self.job, b.copy(), self.budget))
        self.heading.setText(title)
        self.subheading.setText(detail)
        self.arena.board.refresh(b, self.bottom, active and human_turn)
        for strip, color in [(self.arena.top, not self.bottom), (self.arena.bottom, self.bottom)]:
            strip.show_player(color, color == self.human, self.model, active and b.turn == color)
        self.undo_btn.setEnabled(len(self.notation) > int(self.human == chess.BLACK))
        for btn in self.times.buttons():
            btn.setEnabled(self.job is None)
        self.moves.setVisible(bool(self.notation))
        self.empty.setVisible(not self.notation)

    def flip(self):
        self.bottom = not self.bottom
        self.refresh()

    def undo(self):
        if not self.undo_btn.isEnabled():
            return
        self.cancel()
        while self.notation:
            self.position.pop()
            self.notation.pop()
            if self.position.board.turn == self.human:
                break
        self.history()
        self.refresh()

    def new_game(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("New game")
        dialog.setMinimumWidth(310)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 22)
        layout.setSpacing(12)
        layout.addWidget(label("Play as", "heading"))
        for side in (chess.WHITE, chess.BLACK):
            pick = button(chess.COLOR_NAMES[side].title())
            pick.setIcon(piece_icon(chess.Piece(chess.KING, side)))
            pick.clicked.connect(lambda checked=False, s=side: dialog.done(1 if s else 2))
            layout.addWidget(pick)
        result = dialog.exec()
        dialog.deleteLater()
        if result:
            self.start_game(result == 1)

    def start_game(self, side):
        self.cancel()
        self.human = self.bottom = side
        self.position = Position()
        self.notation.clear()
        self.history()
        self.refresh()

    def closeEvent(self, event):
        self.cancel()
        self.engine.jobs.put(None)
        self.engine.wait()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=Path("runs/fp32/latest.pt"))
    args = parser.parse_args()
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window(args.checkpoint)
    window.show()
    window.raise_()
    window.activateWindow()
    app.exec()


if __name__ == "__main__":
    main()
