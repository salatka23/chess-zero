#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace az {
using Bits = std::uint64_t;
using Packed = std::array<Bits, 119>;
enum Piece { Pawn, Knight, Bishop, Rook, Queen, King };

constexpr Bits bit(int sq) { return Bits{1} << sq; }
constexpr int file(int sq) { return sq & 7; }
constexpr int rank(int sq) { return sq >> 3; }
inline int high(Bits bits) { return 63 - std::countl_zero(bits); }
inline int take_high(Bits& bits) {
    const int sq = high(bits);
    bits ^= bit(sq);
    return sq;
}

// Square zero is a1. Rank reflection keeps the king on the e-file.
inline Bits reflect(Bits bits) {
#ifdef _MSC_VER
    return _byteswap_uint64(bits);
#else
    return __builtin_bswap64(bits);
#endif
}

struct Move {
    int from, to, promotion = 0;  // Promotions use the public chess.Move numbering.
    bool operator==(const Move&) const = default;
};

struct Offset { int x, y; };
constexpr Offset directions[] = {{0,1},{1,1},{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1}};
constexpr Offset jumps[] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};

struct Tables {
    Bits rays[64][8]{}, kings[64]{}, knights[64]{}, pawns[2][64]{};
    int plane[64][64]{};

    Tables() {
        for (int sq = 0; sq < 64; ++sq) {
            auto offset = [sq](Offset delta, int step = 1) {
                int x = file(sq) + delta.x * step, y = rank(sq) + delta.y * step;
                return (x < 0 || x >= 8 || y < 0 || y >= 8) ? -1 : y * 8 + x;
            };
            for (int d = 0; d < 8; ++d) {
                for (int step = 1; step <= 7; ++step) {
                    int dst = offset(directions[d], step);
                    if (dst < 0) break;
                    rays[sq][d] |= bit(dst);
                    plane[sq][dst] = d * 7 + step - 1;
                    if (step == 1) {
                        kings[sq] |= bit(dst);
                        if (d & 1) pawns[directions[d].y < 0][sq] |= bit(dst);
                    }
                }
                int dst = offset(jumps[d]);
                if (dst >= 0) {
                    knights[sq] |= bit(dst);
                    plane[sq][dst] = 56 + d;
                }
            }
        }
    }
};
inline const Tables tables;

inline int action(Move m, int side) {
    const int src = m.from ^ (side * 56), dst = m.to ^ (side * 56);
    const int plane = m.promotion && m.promotion != 5
        ? 64 + (m.promotion - 2) * 3 + file(dst) - file(src) + 1
        : tables.plane[src][dst];
    return plane * 64 + src;
}

// The first occupied square remains a possible capture. Discard its continuation.
inline Bits sliding(int sq, Bits occupied, int diagonal) {
    Bits targets = 0;
    for (int d = diagonal; d < 8; d += 2) {
        Bits ray = tables.rays[sq][d], hits = ray & occupied;
        if (hits) {
            const int near = (d < 3 || d == 7) ? std::countr_zero(hits) : high(hits);
            ray ^= tables.rays[near][d];
        }
        targets |= ray;
    }
    return targets;
}

struct Board {
    // White, then Black. Each side is ordered pawn through king.
    std::array<Bits, 12> pieces{};
    Bits rights = 0;  // Rook squares retaining castling rights.
    int ep = -1, ply = 0, clock = 0, repeats = 0;

    int side() const { return ply & 1; }
    Bits men(int s, int p) const { return pieces[6*s + p]; }
    Bits all(int s) const {
        const auto* p = pieces.data() + 6*s;
        return p[0] | p[1] | p[2] | p[3] | p[4] | p[5];
    }
    int type(int s, int sq) const {
        for (int p = 0; p < 6; ++p)
            if (men(s, p) & bit(sq)) return p;
        return -1;
    }
    bool attacked(int sq, int by, Bits occupied) const {
        return (tables.pawns[1-by][sq] & men(by, Pawn)) ||
               (tables.knights[sq] & men(by, Knight)) ||
               (tables.kings[sq] & men(by, King)) ||
               (sliding(sq, occupied, 0) & (men(by, Rook) | men(by, Queen))) ||
               (sliding(sq, occupied, 1) & (men(by, Bishop) | men(by, Queen)));
    }
    bool in_check(int s) const {
        return attacked(high(men(s, King)), 1-s, all(0) | all(1));
    }
    bool insufficient() const {
        for (int p : {Pawn, Rook, Queen})
            if (men(0, p) | men(1, p)) return false;
        Bits knights = men(0, Knight) | men(1, Knight);
        Bits bishops = men(0, Bishop) | men(1, Bishop);
        if (knights) return !bishops && std::has_single_bit(knights);
        constexpr Bits dark = 0xaa55aa55aa55aa55ULL;
        return !(bishops & dark) || !(bishops & ~dark);
    }

    // Only called on generated moves. Repetition distinguishes an EP target only
    // if there is a legal capture, including the pin test after removing both pawns.
    Board after(Move m) const {
        Board b = *this;
        const int us = side(), them = 1-us, p = type(us, m.from);
        const int captured = (p == Pawn && m.to == ep) ? (m.to ^ 8) : m.to;
        const int victim = type(them, captured);
        if (victim >= 0) b.pieces[6*them + victim] ^= bit(captured);
        b.pieces[6*us + p] ^= bit(m.from);
        b.pieces[6*us + (m.promotion ? m.promotion-1 : p)] |= bit(m.to);
        b.rights &= ~(bit(m.from) | bit(m.to));
        if (p == King) {
            b.rights &= ~(Bits{0x81} << (56*us));
            if (std::abs(m.to - m.from) == 2) {
                const int rook = 56*us + (m.to > m.from ? 7 : 0);
                b.pieces[6*us + Rook] ^= bit(rook) | bit((m.from + m.to)/2);
            }
        }
        ++b.ply;
        b.clock = (p == Pawn || victim >= 0) ? 0 : clock + 1;
        b.repeats = 0;
        b.ep = -1;
        if (p == Pawn && std::abs(m.to - m.from) == 16) {
            const int target = (m.from + m.to)/2;
            Bits options = tables.pawns[us][target] & b.men(them, Pawn);
            while (options) {
                b.ep = target;
                if (!b.after({take_high(options), target}).in_check(them)) break;
                b.ep = -1;
            }
        }
        return b;
    }

    // Match python-chess move order for stable PUCT ties and Dirichlet draws.
    void legal(std::vector<Move>& out) const {
        out.clear();
        const int us = side(), them = 1-us, k = high(men(us, King));
        const Bits own = all(us), enemy = all(them), occupied = own | enemy;
        const bool check = attacked(k, them, occupied);
        const Bits exposed = sliding(k, occupied, 0) | sliding(k, occupied, 1);
        auto emit = [&](int src, int dst, int p) {
            if (check || p == King || (exposed & bit(src)) || (p == Pawn && dst == ep)) {
                if (after({src, dst}).in_check(us)) return;
            }
            if (p == Pawn && (rank(dst) == 0 || rank(dst) == 7)) {
                for (int promote = 5; promote >= 2; --promote) out.push_back({src, dst, promote});
            } else {
                out.push_back({src, dst});
            }
        };
        auto normal = [&](int src, int p) {
            Bits targets = 0;
            if (p == Knight) targets = tables.knights[src];
            if (p == King) targets = tables.kings[src];
            if (p == Rook || p == Queen) targets |= sliding(src, occupied, 0);
            if (p == Bishop || p == Queen) targets |= sliding(src, occupied, 1);
            targets &= ~own;
            while (targets) emit(src, take_high(targets), p);
        };
        const Bits pawns = men(us, Pawn);
        Bits pieces_left = own & ~pawns;
        if (check) {
            normal(k, King);
            pieces_left ^= bit(k);
        }
        while (pieces_left) {
            int src = take_high(pieces_left);
            normal(src, type(us, src));
        }
        if (!check && rights) {
            for (int dir : {1, -1}) {
                int rook = 56*us + (dir > 0 ? 7 : 0);
                if (!(rights & bit(rook))) continue;
                Bits path = bit(k + dir) | bit(k + 2*dir);
                if (dir < 0) path |= bit(k - 3);
                if (!(path & occupied) && !attacked(k + dir, them, occupied ^ bit(k)))
                    emit(k, k + 2*dir, King);
            }
        }
        Bits left = pawns;
        while (left) {
            int src = take_high(left);
            Bits targets = tables.pawns[us][src] & enemy;
            while (targets) emit(src, take_high(targets), Pawn);
        }
        const int step = us ? -8 : 8;
        Bits single = (us ? pawns >> 8 : pawns << 8) & ~occupied;
        Bits twice = (us ? single >> 8 : single << 8) & ~occupied & (Bits{255} << (us ? 32 : 24));
        while (single) {
            int dst = take_high(single);
            emit(dst-step, dst, Pawn);
        }
        while (twice) {
            int dst = take_high(twice);
            emit(dst-2*step, dst, Pawn);
        }
        if (ep >= 0) {
            Bits options = tables.pawns[them][ep] & pawns;
            while (options) emit(take_high(options), ep, Pawn);
        }
    }
};

using History = std::vector<Board>;
inline void push(History& history, Move m) {
    Board next = history.back().after(m);
    const int end = static_cast<int>(history.size());
    for (int i = end-4; i >= 0 && end-i <= next.clock; i -= 2) {
        const auto& past = history[i];
        if (past.rights == next.rights && past.ep == next.ep && past.pieces == next.pieces) {
            next.repeats = past.repeats + 1;
            break;
        }
    }
    history.push_back(next);
}

inline void pack(const History& history, Packed& dst) {
    const auto& b = history.back();
    int us = b.side();
    dst.fill(0);
    for (int t = 0; t < 8 && t < static_cast<int>(history.size()); ++t) {
        const auto& frame = history[history.size()-1-t];
        for (int p = 0; p < 12; ++p)
            dst[14*t+p] = us ? reflect(frame.pieces[(p+6)%12]) : frame.pieces[p];
        dst[14*t+12] = frame.repeats >= 1 ? ~Bits{0} : 0;
        dst[14*t+13] = frame.repeats >= 2 ? ~Bits{0} : 0;
    }
    dst[112] = 1-us;
    dst[113] = b.ply;
    for (int s = 0; s < 2; ++s) {
        dst[114+2*s] = (b.rights >> (56*(us^s)+7)) & 1;
        dst[115+2*s] = (b.rights >> (56*(us^s))) & 1;
    }
    dst[118] = b.clock;
}

inline Bits perft(const Board& board, int depth) {
    if (!depth) return 1;
    std::vector<Move> moves;
    board.legal(moves);
    if (depth == 1) return moves.size();
    Bits nodes = 0;
    for (auto m : moves) nodes += perft(board.after(m), depth-1);
    return nodes;
}
}  // namespace az
