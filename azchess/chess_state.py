"""Standard chess, with ranks mirrored for Black and files unchanged."""

from functools import lru_cache

import chess
import numpy as np

HISTORY = 8
FRAME = 14
PLANES = FRAME * HISTORY + 7
ACTIONS = 73 * 64
_DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_KNIGHTS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_RAYS = {(x * d, y * d): i * 7 + d - 1 for i, (x, y) in enumerate(_DIRECTIONS) for d in range(1, 8)}
_RAYS.update({offset: 56 + i for i, offset in enumerate(_KNIGHTS)})


@lru_cache(maxsize=8192)
def action_index(move: chess.Move, turn: chess.Color) -> int:
    """Encode a legal move as plane * 64 + oriented source square."""
    flip = 0 if turn == chess.WHITE else 56
    src, dst = move.from_square ^ flip, move.to_square ^ flip
    dx, dy = dst % 8 - src % 8, dst // 8 - src // 8
    if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        plane = 64 + (move.promotion - chess.KNIGHT) * 3 + dx + 1
    else:
        plane = _RAYS[dx, dy]
    return plane * 64 + src


def _frame(board: chess.Board) -> np.ndarray:
    pieces = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    bits = [
        pieces_of_type & board.occupied_co[color]
        for color in (chess.WHITE, chess.BLACK)
        for pieces_of_type in pieces
    ]
    repeated = board.is_repetition(2)
    bits.extend(
        (chess.BB_ALL if repeated else 0, chess.BB_ALL if repeated and board.is_repetition(3) else 0)
    )
    return np.array(bits, dtype=np.uint64)


class Position:
    """Own the move stack and cache bitboards for the eight-frame observation."""

    def __init__(self, board: chess.Board | None = None):
        self.board = board.root() if board is not None else chess.Board()
        self.frames = [_frame(self.board)]
        if board is not None:
            for move in board.move_stack:
                self.push(move)

    def push(self, move: chess.Move, *, frame: np.ndarray | None = None) -> None:
        self.board.push(move)
        self.frames.append(_frame(self.board) if frame is None else frame)

    def pop(self) -> None:
        self.frames.pop()
        self.board.pop()

    def outcome(self) -> chess.Outcome | None:
        # Adjudicate a draw on the actual third occurrence or 100th reversible ply.
        # A checkmating move still wins on the last ply.
        result = self.board.outcome()
        if result is None and self.frames[-1][-1]:
            return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
        if result is None and self.board.halfmove_clock >= 100:
            return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
        return result

    def pack(self) -> np.ndarray:
        """One uint64 per plane. The last seven words contain scalar features."""
        board = self.board
        us = board.turn
        packed = np.zeros(PLANES, dtype=np.uint64)
        history = packed[: FRAME * HISTORY].reshape(HISTORY, FRAME)
        recent = self.frames[-HISTORY:]
        history[: len(recent)] = recent[::-1]
        if us == chess.BLACK:
            history.byteswap(inplace=True)
            history[:, :6], history[:, 6:12] = history[:, 6:12].copy(), history[:, :6].copy()
        packed[-7:] = (
            us,
            board.ply(),
            board.has_kingside_castling_rights(us),
            board.has_queenside_castling_rights(us),
            board.has_kingside_castling_rights(not us),
            board.has_queenside_castling_rights(not us),
            board.halfmove_clock,
        )
        return packed


def unpack(packed: np.ndarray) -> np.ndarray:
    """Decode a batch of compact replay records into [N,119,8,8] observations."""
    bits = np.ascontiguousarray(packed[:, :-7], dtype="<u8").view(np.uint8)
    planes = np.empty((len(packed), PLANES, 8, 8), dtype=np.float32)
    planes[:, :-7] = np.unpackbits(bits, axis=1, bitorder="little").reshape(len(packed), -1, 8, 8)
    planes[:, -7:] = packed[:, -7:, None, None]
    planes[:, -6] /= 512
    planes[:, -1] /= 100
    return planes
