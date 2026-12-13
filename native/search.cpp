#include "chess.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <memory>

namespace py = pybind11;
namespace az {
struct Node;
struct Edge {
    Move move;
    std::int16_t action;
    int visits = 0;
    double prior = 0;
    double total = 0;
    std::unique_ptr<Node> child;
};

struct Node {
    std::vector<Edge> edges;
    int visits = 0;
    bool expanded = false;
    bool terminal = false;
    double value = 0;

    Edge& select(double cpuct) {
        double scale = cpuct * std::sqrt(1.0 + visits);
        double best = -std::numeric_limits<double>::infinity();
        Edge* winner = &edges.front();
        for (auto& e : edges) {
            double q = e.visits ? e.total / e.visits : 0;
            double score = q + scale * e.prior / (1.0 + e.visits);
            if (score > best) {
                winner = &e;
                best = score;
            }
        }
        return *winner;
    }
};

// Each tree owns its move history and reuses the chosen subtree after a real move.
// No board or Python object is allocated for an unvisited edge.
struct Tree {
    History history;
    std::unique_ptr<Node> root = std::make_unique<Node>();
    std::vector<Move> moves;
    std::vector<std::pair<Node*, Edge*>> path;
    Node* leaf = nullptr;
    Packed state{};

    Tree(std::array<Bits, 12> pieces, Bits rights, int ep, int ply, int clock,
         const std::vector<std::array<int, 3>>& played) {
        Board b{pieces, rights, ep, ply, clock};
        Bits occupied = 0;
        for (auto bits : b.pieces) {
            if (bits & occupied) throw std::invalid_argument("Overlapping pieces");
            occupied |= bits;
        }
        for (int s : {0, 1}) {
            Bits allowed = b.men(s, King) == bit(56*s+4) ? b.men(s, Rook) : 0;
            if (!std::has_single_bit(b.men(s, King)) ||
                (rights & (Bits{0x81} << (56*s)) & ~allowed))
                throw std::invalid_argument("Invalid king or castling rights");
        }
        if (ply < 0 || clock < 0 || ep < -1 || ep > 63 ||
            (rights & ~0x8100000000000081ULL) || b.in_check(1-b.side()))
            throw std::invalid_argument("Invalid standard chess root");
        if (ep >= 0 && (rank(ep) != (b.side() ? 2 : 5) || (occupied & bit(ep)) ||
                        !(b.men(1-b.side(), Pawn) & bit(ep ^ 8))))
            throw std::invalid_argument("Invalid en passant target");
        history.reserve(played.size()+16);
        history.push_back(b);
        moves.reserve(64);
        for (auto [from, to, promotion] : played) {
            Move m{from, to, promotion};
            history.back().legal(moves);
            if (std::find(moves.begin(), moves.end(), m) == moves.end())
                throw std::invalid_argument("Illegal move in position history");
            push(history, m);
        }
    }

    void advance(int index) {
        auto& e = root->edges.at(index);
        if (!e.child) throw std::invalid_argument("Cannot promote an unvisited edge");
        push(history, e.move);
        auto next = std::move(e.child);
        root = std::move(next);
        path.clear();
        leaf = nullptr;
    }

    // The scratch state may refer to a leaf. Replay needs the actual game root.
    py::array_t<Bits> observation() const {
        Packed packed;
        pack(history, packed);
        py::array_t<Bits> result(packed.size());
        std::copy(packed.begin(), packed.end(), result.mutable_data());
        return result;
    }

    // Position keeps unflipped frames. The promoted child already knows whether
    // play has ended, including repetition and the reversible-move limit.
    py::tuple played_frame() const {
        const auto& b = history.back();
        py::array_t<Bits> frame(14);
        std::copy(b.pieces.begin(), b.pieces.end(), frame.mutable_data());
        frame.mutable_at(12) = b.repeats >= 1 ? ~Bits{0} : 0;
        frame.mutable_at(13) = b.repeats >= 2 ? ~Bits{0} : 0;
        return py::make_tuple(frame, root->terminal);
    }

    // Prepare at most one network input, restoring the game history before returning.
    bool prepare(double cpuct) {
        const auto start = history.size();
        path.clear();
        leaf = root.get();
        while (leaf->expanded) {
            auto& e = leaf->select(cpuct);
            path.emplace_back(leaf, &e);
            push(history, e.move);
            if (!e.child) e.child = std::make_unique<Node>();
            leaf = e.child.get();
        }
        if (!leaf->terminal) {
            const auto& b = history.back();
            b.legal(moves);
            if (moves.empty() || b.repeats >= 2 || b.clock >= 100 || b.insufficient()) {
                leaf->terminal = true;
                leaf->value = moves.empty() && b.in_check(b.side()) ? -1 : 0;
            } else {
                pack(history, state);
                leaf->edges.clear();
                leaf->edges.reserve(moves.size());
                for (auto m : moves)
                    leaf->edges.push_back({m, static_cast<std::int16_t>(action(m, b.side()))});
            }
        }
        history.resize(start);
        return !leaf->terminal;
    }

    void backup() {
        double value = leaf->value;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            value = -value;
            ++it->first->visits;
            ++it->second->visits;
            it->second->total += value;
        }
    }

    py::tuple snapshot() const {
        int n = static_cast<int>(root->edges.size());
        py::array_t<std::int16_t> actions(n);
        py::array_t<std::int32_t> visits(n);
        py::array_t<double> priors(n), totals(n);
        py::list played;
        for (int i = 0; i < n; ++i) {
            const auto& e = root->edges[i];
            played.append(py::make_tuple(e.move.from, e.move.to, e.move.promotion));
            actions.mutable_at(i) = e.action;
            visits.mutable_at(i) = e.visits;
            totals.mutable_at(i) = e.total;
            priors.mutable_at(i) = e.prior;
        }
        return py::make_tuple(played, actions, priors, visits, totals);
    }
};

auto inputs(const std::vector<Tree*>& pending) {
    int count = static_cast<int>(pending.size()), width = 0;
    for (auto* tree : pending)
        width = std::max(width, static_cast<int>(tree->leaf->edges.size()));
    py::array_t<Bits> states({count, 119});
    py::array_t<std::int16_t> actions({count, width});
    for (int i = 0; i < count; ++i) {
        const auto& edges = pending[i]->leaf->edges;
        const auto& state = pending[i]->state;
        std::copy(state.begin(), state.end(), states.mutable_data(i));
        auto* row = actions.mutable_data(i);
        for (size_t j = 0; j < edges.size(); ++j) row[j] = edges[j].action;
        std::fill(row + edges.size(), row + width, -1);
    }
    return std::make_pair(std::move(states), std::move(actions));
}

void expand(const std::vector<Tree*>& pending, int width, const py::tuple& result) {
    const auto count = static_cast<py::ssize_t>(pending.size());
    auto probs = result[0].cast<py::array_t<float>>();
    auto values = result[1].cast<py::array_t<float>>();
    auto p = probs.unchecked<2>();
    auto v = values.unchecked<1>();
    if (p.shape(0) != count || p.shape(1) != width || v.shape(0) != count)
        throw std::invalid_argument("Evaluator returned incorrect batch dimensions");
    for (int i = 0; i < count; ++i) {
        auto& node = *pending[i]->leaf;
        for (size_t j = 0; j < node.edges.size(); ++j) node.edges[j].prior = p(i, j);
        node.value = v(i);
        node.expanded = true;
    }
}

void evaluate_leaves(const std::vector<Tree*>& pending, const py::function& evaluate) {
    if (pending.empty()) return;
    auto [states, actions] = inputs(pending);
    expand(pending, static_cast<int>(actions.shape(1)), evaluate(states, actions));
}

// Each lane owns disjoint games. Enqueue one GPU batch, then work on the
// other lane until the first needs its evaluations for the next selection.
void pipelined_search(const std::vector<Tree*>& batch, const py::function& submit,
                      int simulations, double cpuct) {
    struct Lane {
        std::vector<Tree*> pending;
        int width = 0;
        py::object collect;
    } lanes[2];
    const size_t split = (batch.size() + 1) / 2;
    for (int step = 0; step <= simulations; ++step) {
        for (int i = 0; i < 2; ++i) {
            auto& lane = lanes[i];
            const size_t begin = i ? split : 0, end = i ? batch.size() : split;
            if (step > 0) {
                if (lane.collect) {
                    expand(lane.pending, lane.width, lane.collect());
                    lane.collect = py::object();
                }
                for (size_t j = begin; j < end; ++j) batch[j]->backup();
            }
            if (step == simulations) continue;
            lane.pending.clear();
            for (size_t j = begin; j < end; ++j)
                if (batch[j]->prepare(cpuct)) lane.pending.push_back(batch[j]);
            if (!lane.pending.empty()) {
                auto [states, actions] = inputs(lane.pending);
                lane.width = static_cast<int>(actions.shape(1));
                lane.collect = submit(states, actions, i);
            }
        }
    }
}

void search(const std::vector<Tree*>& batch, const py::function& evaluate,
            int simulations, const py::object& noise, double cpuct, const py::object& submit) {
    std::vector<Tree*> pending;
    pending.reserve(batch.size());
    for (auto* tree : batch) {
        if (!tree) throw std::invalid_argument("Missing tree");
        if (!tree->root->expanded) {
            if (!tree->prepare(cpuct)) throw std::invalid_argument("Cannot search a terminal position");
            pending.push_back(tree);
        }
    }
    evaluate_leaves(pending, evaluate);
    if (!noise.is_none()) {
        for (auto* tree : batch) {
            auto& edges = tree->root->edges;
            auto samples = noise(edges.size()).cast<py::array_t<double>>();
            auto draw = samples.unchecked<1>();
            if (draw.shape(0) != static_cast<py::ssize_t>(edges.size()))
                throw std::invalid_argument("Invalid Dirichlet noise dimensions");
            for (size_t i = 0; i < edges.size(); ++i) {
                // Match NumPy's FP32 prior scaling before adding FP64 noise.
                edges[i].prior = static_cast<float>(0.75 * edges[i].prior) + 0.25 * draw(i);
            }
        }
    }
    if (!submit.is_none() && batch.size() >= 2) {
        pipelined_search(batch, submit.cast<py::function>(), simulations, cpuct);
        return;
    }
    for (int i = 0; i < simulations; ++i) {
        pending.clear();
        for (auto* tree : batch)
            if (tree->prepare(cpuct)) pending.push_back(tree);
        evaluate_leaves(pending, evaluate);
        for (auto* tree : batch) tree->backup();
    }
}
}  // namespace az

PYBIND11_MODULE(_native, m) {
    using namespace az;
    py::class_<Tree>(m, "Tree")
        .def(py::init<std::array<Bits, 12>, Bits, int, int, int,
                      const std::vector<std::array<int, 3>>&>())
        .def("advance", &Tree::advance)
        .def("observation", &Tree::observation)
        .def("played_frame", &Tree::played_frame)
        .def("snapshot", &Tree::snapshot)
        .def("perft", [](const Tree& t, int depth) {
            if (depth < 0 || depth > 7) throw std::invalid_argument("Expected depth 0 through 7");
            return perft(t.history.back(), depth);
        });
    m.def("search", &az::search, py::arg("batch"), py::arg("evaluate"), py::arg("simulations"),
          py::arg("noise"), py::arg("cpuct"), py::arg("submit") = py::none());
}
