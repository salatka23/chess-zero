"""Interactive board widget with chess.svg pieces from python-chess."""

import chess
import chess.svg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QMenu, QWidget

LIGHT = "#e7ebd8"
DARK = "#62897b"


def piece_icon(piece, size=48):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(chess.svg.piece(piece).encode()).render(painter)
    painter.end()
    return QIcon(pixmap)


class Board(QWidget):
    moved = Signal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self.position = chess.Board()
        self.bottom = chess.WHITE
        self.playable = False
        self.selected = self.press = self.drag = None
        self.pieces = {
            piece: QSvgRenderer(chess.svg.piece(piece).encode())
            for piece in map(chess.Piece.from_symbol, "PNBRQKpnbrqk")
        }
        self.setMouseTracking(True)
        self.setAccessibleName("Chessboard")

    def refresh(self, position, bottom, playable):
        self.position, self.bottom, self.playable = position, bottom, playable
        self.clear_selection()

    def clear_selection(self):
        self.selected = self.press = self.drag = None
        self.unsetCursor()
        self.update()

    def square(self, point):
        if not self.rect().contains(point.toPoint()):
            return None
        col, row = int(8 * point.x() / self.width()), int(8 * point.y() / self.height())
        sq = chess.square(col, 7 - row)
        return sq if self.bottom else 63 - sq

    def tile(self, square):
        sq = square if self.bottom else 63 - square
        s = self.width() / 8
        return QRectF(chess.square_file(sq) * s, (7 - chess.square_rank(sq)) * s, s, s)

    def paintEvent(self, event):
        p = QPainter(self)
        s = self.width() / 8
        b = self.position
        last = b.peek() if b.move_stack else None
        check = b.king(b.turn) if b.is_check() else None
        moves = {m.to_square for m in b.legal_moves if m.from_square == self.selected}
        p.setFont(QFont("Segoe UI", max(8, int(s * 0.107)), QFont.Bold))
        for sq in chess.SQUARES:
            rect = self.tile(sq)
            dark = bool(chess.BB_DARK_SQUARES & chess.BB_SQUARES[sq])
            color = DARK if dark else LIGHT
            if last and sq in (last.from_square, last.to_square):
                color = "#a5ba66" if dark else "#dce991"
            if sq == self.selected:
                color = "#eac16e"
            if sq == check:
                color = "#ef8374"
            p.fillRect(rect, QColor(color))
            p.setPen(QColor(LIGHT if dark else DARK))
            label = rect.adjusted(4, 2, -4, -2)
            if rect.left() == 0:
                p.drawText(label, Qt.AlignLeft | Qt.AlignTop, chess.square_name(sq)[1])
            if rect.bottom() == self.height():
                p.drawText(label, Qt.AlignRight | Qt.AlignBottom, chess.square_name(sq)[0])

        p.setRenderHint(QPainter.Antialiasing)
        for sq, piece in b.piece_map().items():
            if self.drag is None or sq != self.selected:
                self.pieces[piece].render(
                    p, self.tile(sq).adjusted(0.05 * s, 0.05 * s, -0.05 * s, -0.05 * s)
                )
        for sq in moves:
            rect = self.tile(sq)
            if b.piece_at(sq):
                p.setPen(QPen(QColor(21, 61, 50, 140), s * 0.065))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(rect.center(), s * 0.448, s * 0.448)
            else:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(21, 61, 50, 110))
                p.drawEllipse(rect.center(), s * 0.145, s * 0.145)
        if self.drag is not None:
            rect = QRectF(0, 0, s, s)
            rect.moveCenter(self.drag)
            self.pieces[b.piece_at(self.selected)].render(p, rect)
        p.end()

    def mousePressEvent(self, event):
        if not self.playable:
            return
        if event.button() != Qt.LeftButton:
            self.clear_selection()
            return
        sq = self.square(event.position())
        if sq is not None and self.position.color_at(sq) == self.position.turn:
            self.selected = sq
            self.press = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
        elif self.selected is not None:
            self.try_move(sq)

    def mouseMoveEvent(self, event):
        if not self.playable:
            return
        if self.press is not None:
            if (self.press - event.position()).manhattanLength() >= QApplication.startDragDistance():
                self.drag = event.position()
                self.update()
        else:
            sq = self.square(event.position())
            own = sq is not None and self.position.color_at(sq) == self.position.turn
            self.setCursor(Qt.OpenHandCursor if own else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self.press is None or event.button() != Qt.LeftButton:
            return
        sq = self.square(event.position())
        self.press = self.drag = None
        self.unsetCursor()
        if sq is not None and sq != self.selected:
            self.try_move(sq)
        self.update()

    def try_move(self, target):
        choices = [
            m
            for m in self.position.legal_moves
            if m.from_square == self.selected and m.to_square == target
        ]
        self.clear_selection()
        if not choices:
            return
        if len(choices) == 1:
            self.moved.emit(choices[0])
            return
        menu = QMenu(self)
        actions = {}
        for move in choices:
            piece = chess.Piece(move.promotion, self.position.turn)
            action = menu.addAction(piece_icon(piece), chess.piece_name(move.promotion).title())
            actions[action] = move
        picked = menu.exec(self.mapToGlobal(self.tile(target).center().toPoint()))
        if picked:
            self.moved.emit(actions[picked])
        menu.deleteLater()
