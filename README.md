# Chess Zero

This project trains a small AlphaZero-style chess network from random weights on one GPU. PyTorch provides the network and CUDA operations. The C++20 backend implements standard chess and batched tree search. [python-chess](https://python-chess.readthedocs.io/) tracks played moves and supplies the reference implementation. Training starts without engine evaluations, human games or pretrained weights.

The board and move representations follow Tables S1 and S2 of [Silver et al., 2017](https://arxiv.org/pdf/1712.01815). This implementation uses batched search, optional CPU/GPU overlap and a single learner. The scale, search budget, heads and training schedule are choices for this project.

## Get the project

Install Git LFS before cloning to retrieve the model checkpoints and game history. If you have already cloned the repository, run `git lfs pull` in the project directory.

```sh
git lfs install
git clone https://github.com/salatka23/chess-zero.git
cd chess-zero
git lfs pull
```

Follow [Setup on another machine](#setup-on-another-machine) for the dependencies. The [iteration-four checkpoint](runs/hour-20261213-224941/before.pt) includes the optimizer, training replay and random number generator states.

## First hour of training on the RTX 5080

The [starting checkpoint](runs/hour-20261213-224941/before.pt) was already at iteration 4. The [one-hour checkpoint](runs/hour-20261213-224941/after-1h.pt) finished at iteration 187. This archive stays fixed when `runs/fp32/latest.pt` advances. Both files can resume training. The 2,574,138-parameter model stayed in FP32.

The run finished its last iteration at 60 minutes and 9 seconds. It generated 46,848 games and 6,487,705 positions over 183 iterations. Each iteration used 256 games, 32 simulations per move, a 50,000-position replay buffer and 1,024 SGD updates with batches of 128. C++ search overlapped with CUDA Graph inference.

**Playing strength.** The one-hour model won 150 games, drew 106 and lost 0 against the starting model. It scored 79.3% counting a draw as half a point. Both sides got 32 simulations per move and played both colors from each of 128 seeded four-ply openings. This comparison only measures the two checkpoints against each other. [Match records](runs/hour-20261213-224941/match.json) include the moves and termination reasons.

```sh
python -m azchess match runs/hour-20261213-224941/after-1h.pt runs/hour-20261213-224941/before.pt --pairs 128 --simulations 32 --max-plies 256 --seed 123 --backend cpp --device cuda --cuda-graphs
```

**Training loss.** This first run used cross-entropy over legal moves only. Comparing the first and last ten iterations, mean total loss went from 2.925 to 2.350. Policy cross-entropy fell from 2.866 to 2.295 and value MSE went from 0.059 to 0.055. See [per-iteration losses](runs/hour-20261213-224941/loss.csv) and [full metrics](runs/hour-20261213-224941/metrics.jsonl).

![Training loss over the hour](runs/hour-20261213-224941/loss.png)

**Fresh positions.** A separate CPU evaluator sampled 1,024 positions from each of 30 newly played batches, starting at iteration 42. For each batch it scored the starting model and the model immediately before and after the learner trained on that batch. Before training on each batch, value MSE averaged 0.307, compared with 0.263 for always predicting a draw. After training on the batch, MSE averaged 0.018. This gap suggests overfitting. These samples come from changing self-play games, and positions in a game are correlated.

The policy target is a distribution of search visits. Subtracting its entropy from cross-entropy gives the KL divergence from search to the network. On those same samples this averaged 0.991 nats for the starting model and 0.354 for the model that generated the games. See the [diagnostic plot](runs/hour-20261213-224941/fresh.png) and [sampled metrics](runs/hour-20261213-224941/fresh_eval.jsonl). To regenerate the plots, install Matplotlib and run `plot.py` and `plot_fresh.py` in the [run directory](runs/hour-20261213-224941/).

## Second hour with full policy loss and deeper search

The second hour resumed from iteration 187 with the existing optimizer, replay and RNG state. It used 128 simulations per move, 256 games and 256 SGD updates per iteration, batches of 128 and a 500,000-position replay buffer. The full policy loss now includes all 4,672 outputs. The two hours have different loss scales, search budgets and replay settings.

The run ended at iteration 250 after 60 minutes and 38 seconds, including the last iteration. The 63 iterations generated 16,128 games, 2,281,883 training positions and 284,267,873 neural network evaluations. Training stayed in FP32.

The following command repeats the settings in a fresh directory.

```sh
python -m azchess train --resume runs/hour-20261213-224941/after-1h.pt --run runs/repeat --seconds 3600 --checkpoint-every 5 --device cuda --backend cpp --cuda-graphs --overlap --simulations 128 --games 256 --steps 256 --batch-size 128 --replay-size 500000 --eval-positions 1024
```

In the last ten iterations, value MSE averaged 0.468 on positions scored before training on them. Predicting a draw on those positions gave 0.611. The raw policy's top move was legal on 25,485 of the same 25,920 distinct observations from the first checkpoint match, up from 613 at iteration 187. Search still enforces legal moves.

At 128 simulations per move for both models, iteration 250 scored 185 wins, 70 draws and 1 loss against iteration 187. Each model played both colors from the same 128 four-ply openings using seed 123. The 256-ply limit after the opening accounted for 31 of the draws. These results measure the combined changes and extra training against the previous model only.

The local [run directory](runs/hour2-128sims-20261214/) contains the [before](runs/hour2-128sims-20261214/before.pt) and [after](runs/hour2-128sims-20261214/after-1h.pt) checkpoints, [loss curves](runs/hour2-128sims-20261214/loss.png), [fresh-position checks](runs/hour2-128sims-20261214/fresh.png), [CSV](runs/hour2-128sims-20261214/loss.csv), [match records](runs/hour2-128sims-20261214/match.json) and [legality results](runs/hour2-128sims-20261214/legality.json). Open `loss.html` locally for interactive curves.

## Third hour on the RTX 5080

The third hour continued from [iteration 250](runs/hour3-128sims-20261214/before.pt) to [iteration 308](runs/hour3-128sims-20261214/after-1h.pt). The model, optimizer, random generators and 500,000-position replay buffer carried over. The same FP32 configuration used 128 simulations per move, 256 games and 256 SGD updates of 128 samples per iteration. The desktop app loads the latest version through `runs/fp32/latest.pt`.

The run completed its last iteration at 60 minutes and 15 seconds. It added 14,848 games, 2,264,305 training positions, 281,221,422 network evaluations and 14,848 SGD updates. Mean training loss fell from 2.562 in the first ten iterations to 2.498 in the last ten. Policy loss fell from 2.286 to 2.200 and value MSE rose from 0.276 to 0.299.

On fresh positions from the last ten batches, value MSE averaged 0.516 against 0.760 for always predicting a draw. On the fixed 25,920 observations from the first-hour match, the raw policy's highest-scoring action was legal 98.83% of the time, up from 98.32%. The [fixed-position results](runs/hour3-128sims-20261214/legality.json) cover both match positions and random games.

Iteration 308 won 152 games, drew 86 and lost 18 against iteration 250, scoring 76.2% of the available points. Both models used 128 simulations per move, playing both colors from 128 seeded openings. The 256-ply limit accounted for 31 of the draws. The [match records](runs/hour3-128sims-20261214/match.json) include every move. To repeat the comparison, run the following command.

```sh
python -m azchess match runs/hour3-128sims-20261214/after-1h.pt runs/hour3-128sims-20261214/before.pt --pairs 128 --simulations 128 --max-plies 256 --seed 123 --backend cpp --device cuda --cuda-graphs
```

[Training curves](runs/hour3-128sims-20261214/loss.png) · [Fresh-position checks](runs/hour3-128sims-20261214/fresh.png) · [Per-iteration CSV](runs/hour3-128sims-20261214/loss.csv) · [Interactive plots](runs/hour3-128sims-20261214/loss.html) · [Training settings](runs/hour3-128sims-20261214/started.json)

## Play against the checkpoint

On this Windows machine, double-click **Play Chess.cmd**. For a fresh install, add the optional GUI dependency with `python -m pip install -e ".[play]"` in the project environment. From the project directory, `python -m azchess.play` opens the board using `runs/fp32/latest.pt`. Pass another training checkpoint as the first argument to play against it instead.

You start as White. Click a piece and its destination or drag it. **New game** lets you choose either color. **Undo** (Ctrl+Z) cancels an active search or takes back the last pair of moves. **Flip** (F) changes only the view. Choose 1, 3, 5 or 10 seconds per computer move. The default is 5 seconds.

The app loads the checkpoint once, warms up the evaluator and runs noise-free PUCT on a worker thread. Search adds simulations to one tree until the time budget expires and plays the most visited move. The app uses C++ search and CUDA Graphs when available, with Python and CPU fallbacks. It reads the model without training or saving to the checkpoint.

## Continue the local run

In PowerShell, from the project directory, use the existing virtual environment.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m azchess train --device cuda --backend cpp --cuda-graphs --overlap --resume runs/fp32/latest.pt --iterations 5 --games 256 --steps 256 --simulations 128 --replay-size 500000 --eval-positions 1024
& $python -m azchess analyze runs/fp32/latest.pt --moves e2e4 e7e5 --simulations 128
& $python -m pytest -q
```

Each iteration plays a batch of games and performs SGD updates. By default each iteration replaces `latest.pt` via a temporary file. Use `--checkpoint-every N` to save less often. Metrics and games are still logged after every iteration, so a crash can leave logs ahead of the checkpoint. Resume in a fresh directory in this case. A timed run uses `--seconds 3600` in place of `--iterations`, finishes its current iteration and always saves at the end.

The checkpoint holds the network including BatchNorm statistics, momentum buffers, replay, configuration, iteration, NumPy generator and PyTorch CPU RNG. Sampling uses NumPy. There are no stochastic CUDA layers. Resuming restores these states, though floating-point differences across devices can change search trajectories. Stopping mid-iteration leaves the last completed checkpoint.

- `--eval-positions 1024` scores a separate random sample from the new games before SGD without advancing the training RNG. Under `fresh`, `raw_legal / positions` is the unmasked top-choice legality rate. `policy_loss` uses all outputs, while `legal_policy_loss` normalizes only the legal moves. Compare `value_loss` with `draw_mse`, the error from predicting zero on that same sample.
- `games.jsonl` records each game's UCI moves, result and termination reason.
- `metrics.jsonl` records search throughput, batch sizes, training losses, outcomes and GPU memory. `peak_allocated_mib` counts live tensor storage, while `peak_reserved_mib` includes PyTorch allocator reservations. Both exclude the CUDA context, driver and other applications.
- `evaluator_s` is part of `selfplay_s`. It includes host transfers, network inference, legal-move scoring and the synchronous result copy. `inference_graph_capture_s` is the part of `evaluator_s` spent warming and capturing new batch shapes. The remaining `selfplay_s - evaluator_s` covers search, game bookkeeping and evaluator setup. `train_s` includes replay assembly and SGD.
- `reference-004.pt` freezes the weights and a 16-position batch from iteration four so later training can change `latest.pt` without moving this baseline.

To start over, choose a new directory. A fresh run refuses to replace an existing checkpoint. Use `--resume` with a different `--run` to branch an experiment. A resume keeps the model shape and RNG state. Older checkpoints retain their saved replay and update counts unless overridden. All training now uses full policy cross-entropy, including when continuing a legal-only checkpoint. Explicit settings such as `--games`, `--batch-size`, `--simulations` and `--lr` override saved values.

```powershell
& $python -m azchess train --device cuda --run runs/new --iterations 1 --channels 128 --blocks 8 --games 16 --simulations 128 --batch-size 128
& $python -m azchess train --help
```

## Setup on another machine

Use Python 3.10+ and install a CUDA-enabled PyTorch build for the GPU using the [PyTorch installer](https://pytorch.org/get-started/locally/). Locally tested with Python 3.13, PyTorch 2.11.0+cu128, NumPy 2.2.4 and chess 1.11.2. The local virtual environment reuses the installed PyTorch and NumPy via system site packages. On a clean machine, run the following in a fresh virtual environment after installing PyTorch.

```sh
python -m pip install -e ".[test,native]"
python build_native.py
python -m pytest -q
python -m azchess train --run runs/smoke --device cpu --channels 16 --blocks 1 --games 2 --simulations 2 --max-plies 8 --steps 2 --batch-size 4
```

The short CPU command exercises the pipeline. Its low ply cap produces mostly draw targets.

The native build requires a C++20 compiler and Python development headers. Windows uses Visual Studio C++ Build Tools, Linux can use g++. Run `python build_native.py` again after changing the C++ sources. The extension stays local to the interpreter and OS. For Python-only use, omit the native extra and build step.

## Search and throughput

The `train`, `match` and `analyze` commands accept `--backend auto|cpp|python`. Auto selects C++ when built and otherwise uses Python. Explicit `cpp` reports a missing build. The search backend and CUDA Graphs are runtime choices and can change on resume.

- `native/chess.hpp` computes bitboard attacks, legal moves, castling, promotions, en passant, repetition, draw states and observations. `native/search.cpp` implements PUCT selection, expansion, backup and subtree promotion. One batched NumPy callback per search round sends only the nonterminal leaves to the network. The code preserves the Python move order, tie breaks and NumPy noise stream.
- Python samples real moves, tracks the game for logging and labels, stores replay and runs SGD. C++ supplies the root observation, promoted child's history frame and terminal flag. Python checks the result when a game ends or reaches the ply limit. The Python backend remains available for comparison.
- `--cuda-graphs` enables FP32 GPU bitboard decoding and captured inference and training. The evaluator caches up to eight exact batch shapes. The first call for each shape pays for capture. Search consumes each output before the next replay. Inference queues action indices before the network runs and masks illegal moves outside the graph.
- When training with graphs, each iteration uploads the packed replay window once. GPU memory use therefore grows with the replay size. NumPy still samples the same rows. The first three real updates warm up the training stream. Subsequent updates replay a forward/backward graph, check that the gradient norm is finite, then replay clipping and SGD. Short runs of up to three updates stay eager. Omit `--cuda-graphs` for CPU runs or eager training.
- `--games` is the maximum inference batch size. A game stops contributing when it ends. `--batch-size` sets the SGD batch size. Set `--steps` equal to `--games` for one optimizer update per game. Larger groups mean less frequent network refreshes and faster replay turnover. They can change the learning curve.

### Overlap CPU search and GPU inference

For a 256-game training run, add `--overlap` to C++ search with CUDA Graphs. This is opt-in. The command below compares one iteration per mode in temporary directories, using identical starting weights and random generator states. It checks hashes for the game log, replay, trained weights, momentum and RNG states. Rebuild the C++ extension first if it predates the overlap option.

```powershell
& $python build_native.py
& $python bench_search.py runs/fp32/latest.pt --device cuda --compare-overlap --train-games 256
```

With 192 or more games still active, the C++ loop divides independent trees into two groups. While CUDA evaluates one group's leaves, the CPU backs up results and selects leaves for the other. Each group owns a separate pinned host buffer and completion event. Before each game selects another leaf, search waits for its previous result. The number of simulations and ordering of root noise and move sampling are unchanged.

Below 192 games the implementation keeps one batch because splitting smaller batches cost more on the local RTX 5080 than it saved. Both cases use the queued transfer buffers. Graphs round batch capacity up to a multiple of eight, mask padded actions and discard extra outputs. Different batch shapes can introduce small FP32 rounding differences, so exact game trajectories can vary with hardware or weights.

In overlap mode, `second_lane_batches` counts submissions for the second group. `evaluator_s` counts time spent submitting and collecting results, including exposed waits. GPU work performed concurrently with tree search is already included in `selfplay_s`. Compare wall times for the same workload instead of adding GPU time to CPU time.

On the RTX 5080, three trials per mode from iteration four gave these medians for 256 games, 32 simulations per move and 1,024 SGD updates. The middle row uses the same split and pinned buffers as overlap, with an immediate wait after each submission. This control isolates the contribution of running C++ search during GPU inference. All nine runs produced identical game records, replay, weights, momentum and RNG states. Timings include graph setup and exclude checkpoint and log I/O.

| Scheduling | Self-play | Self-play plus training | Games/hour |
|---|---:|---:|---:|
| Original synchronous batches | 20.29 s | 24.48 s | 37,647 |
| Split batches with immediate waits | 19.24 s | 23.44 s | 39,317 |
| Split batches with overlap | 17.61 s | 21.90 s | 42,075 |

### Compare search implementations

Run a controlled comparison from the same checkpoint and game log. The optional `--train-games` phase writes each iteration to a temporary directory, sets deterministic cuDNN and checks the hashes of the games, replay, updated weights, momentum buffers and random generator states. Ordinary training leaves the cuDNN algorithm choice unchanged and can vary across runs.

```powershell
& $python bench_search.py runs/fp32/latest.pt --device cuda --cuda-graphs --batches 64 256 --repeats 3 --train-games 64
```

The first phase searches 256 positions from the log with 32 simulations each. It rotates the execution order and compares the legal actions, priors, visits and backed-up totals at every root. It includes constructing fresh trees from the recorded history. Full self-play reuses subtrees and includes the declining batch size as games end.

### Local measurements without overlap

On the RTX 5080 with the Ryzen 7 5800X and the iteration-four checkpoint, three rotated trials gave the following median search rates. The denominator is elapsed search time, including board operations and network evaluation. All three paths produced identical root actions, visits, priors and value totals.

| Concurrent positions | Python | C++ | C++ with CUDA Graphs |
|---:|---:|---:|---:|
| 64 | 5,212 eval/s | 13,947 eval/s | 56,083 eval/s |
| 256 | 6,492 eval/s | 32,822 eval/s | 74,616 eval/s |

The full-iteration comparison used deterministic cuDNN, 32 simulations per move, 128 samples per SGD step and four steps per game. Each run resumed the same iteration-four checkpoint in a fresh directory. Times are medians of three trials per variant, including graph capture and excluding checkpoint and log I/O. One trial per variant included detailed profiling. The other two reversed execution order. Within each group size, the games, replay tensors, trained weights including BatchNorm state, optimizer momentum and random generator states matched exactly.

| Games | Previous C++ and inference graphs | Current C++ and graphs | Previous games/hour | Current games/hour | Gain |
|---:|---:|---:|---:|---:|---:|
| 128 | 20.98 s | 14.36 s | 21,968 | 32,097 | 46% |
| 256 | 38.10 s | 24.42 s | 24,186 | 37,735 | 56% |

The 24.42-second iteration spent 12.79 s evaluating positions, 1.96 s warming and capturing 176 inference graphs, 5.48 s on search and game logic, and 4.19 s on replay and SGD. There were 1,322,612 evaluations across 8,193 batches averaging 161.4 positions. Peak PyTorch reservations reached 1,238 MiB. A separate CUDA-event benchmark on resident inputs of batch size 161 measured 1.28 ms for the eight residual blocks and 1.46 ms for a whole forward pass. These are medians of seven rotated trials with 64 graph replays per trial. They exclude host transfers and search.

The next kernel experiment should target the 128-channel 3×3 convolutions. At batch size 161, a graph of the two convolutions alone took 0.130 ms, compared with 0.160 ms for a full residual block. These isolated times help identify expensive operations. Recheck any speedup in self-play with the same search budget and inputs.

The historical throughput test used `--games 256 --steps 1024 --simulations 32`. It contributed 41,479 samples to a 50,000-position replay window. The benchmark script keeps four updates per game for historical comparisons.

## How a position becomes a training sample

1. `azchess/chess_state.py` stores eight frames of bitboards. All frames use the current side's perspective, newest first. Ranks flip for Black. Each frame has 12 piece planes and two repetition planes. Seven scalar planes encode color, ply count divided by 512, castling rights and halfmove clock divided by 100. A FEN alone has no previous frames. Use `--moves` to supply history.
2. `azchess/network.py` applies a 128-channel stem and eight residual blocks with two 3×3 convolutions each. The 2,574,138-parameter model emits 73 × 64 move logits and one tanh value for the side to move. The policy index is `plane * 64 + oriented_source_square`. There are 56 sliding planes, 8 knight planes and 9 underpromotion planes. The CLI runs the model in FP32, with TF32 disabled for matrix multiplication and convolution.
3. `azchess/search.py` uses PUCT with an exploration coefficient of 1.5. One leaf per active game goes into a shared inference call each round. Only legal actions enter the softmax. Terminal positions bypass the model. Values change sign at each edge during backup.
4. `azchess/selfplay.py` plays 16 games per iteration, retaining the chosen child's subtree. The new training default is 128 additional simulations per move. Root priors mix in 25% Dirichlet noise with alpha 0.3. Moves are sampled from visit proportions for the first 30 plies. Later moves maximize visits with random tie-breaking. Threefold repetition and 100 reversible plies are adjudicated on occurrence. Unfinished games at 256 plies are labeled draws and counted separately.
5. `azchess/training.py` retains up to 500,000 recent positions in host memory by default. Each sample has packed observations, legal action indices, normalized visits and a signed result. By default each iteration trains 16 batches of 128 sampled with replacement. Policy cross-entropy normalizes all 4,672 logits before gathering the visited moves. This gives illegal actions a zero target and a gradient that suppresses their probability. Search still normalizes only legal moves. Training adds the policy loss to value MSE. SGD uses momentum 0.9, learning rate 0.01, weight decay 0.0001 and gradient norm clipping at 5.

## Measure inference and playing strength separately

```powershell
& $python -m azchess bench runs/fp32/reference-004.pt --device cuda --repeats 100
& $python -m azchess bench runs/fp32/latest.pt --device cuda --batch-size 32 --save-reference runs/fp32/batch32.pt
& $python -m azchess match runs/fp32/latest.pt runs/fp32/reference-004.pt --pairs 8 --simulations 32 --save-games runs/match.json
```

`bench` uses real replay positions. A saved reference includes the weights, packed inputs, legal moves, probabilities and values. Replaying it reports maximum absolute errors and top-move agreement. The first forward pass is timed separately. After 10 warmups, five trials alternate measurement order and report median per-batch wall time with CUDA synchronization at trial boundaries.

- `forward_ms` times the model alone on resident input. `evaluator_ms` includes unpacking, transfers, the model, legal masking and returning CPU results. Both exclude tree traversal and move generation.
- `evals_per_s` in the training log counts evaluated positions divided by total self-play time. Watch this number when investigating application-level improvements.
- `match` runs a pair of games per seeded four-ply opening, swapping colors. It uses greedy visit selection, equal search budgets, no root noise and a fresh tree per move. The score is from the first checkpoint's perspective. Use different checkpoints and enough pairs to measure playing strength. A self-match checks the harness.

## Move to Colab later

Google lists the [G4 GPU as an RTX PRO 6000 Blackwell with 96 GB](https://docs.cloud.google.com/compute/docs/gpus/). Its [Colab FAQ](https://research.google.com/colaboratory/faq.html) restricts chess training on free managed runtimes without a positive compute balance. Use a permitted paid runtime with a positive balance. Check the actual GPU name printed by the notebook.

1. The native bundle includes C++ source, tests, notebook, iteration-four checkpoint, training moves and frozen reference. To transfer newer training progress, build a new bundle with the command below. The script refuses to overwrite an existing archive.
2. Put the desired archive at `My Drive/ai_chess/ai_chess.zip`. Open `colab.ipynb` in Colab and select G4 GPU.
3. Run the cells to compile the native extension on Linux, benchmark the fixed positions and continue training. The notebook reads the bundled seed on the first run, then resumes from `My Drive/ai_chess/g4/latest.pt`. Choose a new run directory to switch seeds. The training cell uses 64 games, 128 simulations per move and 64 SGD steps with FP32 CUDA Graphs.

```powershell
& $python bundle.py runs/fp32/latest.pt --reference runs/fp32/reference-004.pt --games-log runs/fp32/games.jsonl --output ai_chess_new.zip
```
