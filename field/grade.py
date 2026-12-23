"""Grade engines by what their moves cost, in percent of a full win, according to a strong judge.

usage: grade.py JUDGE SAMPLES COUNT "label|command|Option=value ..." ...
The commands "random" and "greedy" (take the most valuable piece, else a random move) serve as yardsticks.
"""
import json, math, os, random, re, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import chess

judge, samples, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
cache_path = os.path.join(tempfile.gettempdir(), "grade_cache.json")
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

def positions():
    out, step = [], 32 * 1009
    size = os.path.getsize(samples)
    with open(samples, "rb") as f:
        at = 0
        while len(out) < count and at < size:
            f.seek(at); r = f.read(32); at += step
            occ, b, k = struct.unpack_from("<Q", r)[0], chess.Board(None), 0
            for s in range(64):
                if occ >> s & 1:
                    b.set_piece_at(s, chess.Piece.from_symbol("PpNnBbRrQqKk"[(r[8 + k // 2] >> (4 * (k & 1))) & 15])); k += 1
            b.turn = r[27] == 0
            if abs(struct.unpack_from("<h", r, 24)[0]) < 400 and b.is_valid() and b.legal_moves.count() > 5: out.append(b.fen())
    return out

class Uci:
    def __init__(self, cmd, options=()):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for o in options: self.say("setoption name %s value %s" % tuple(o.split("=")))
    def say(self, x): self.p.stdin.write(x + "\n"); self.p.stdin.flush()
    def go(self, fen, how):
        self.say(f"position fen {fen}"); self.say(how); score = 0
        while not (l := self.p.stdout.readline()).startswith("bestmove"):
            if not l: raise RuntimeError("engine stopped")
            if m := re.search(r"score (cp|mate) (-?\d+)", l): score = int(m[2]) if m[1] == "cp" else (5000 if int(m[2]) > 0 else -5000)
        return l.split()[1], score

win = lambda cp: 1 / (1 + math.exp(-cp / 250))
fens = positions()
VAL = {None: 0, 1: 1, 2: 3, 3: 3, 4: 5, 5: 9}

def moves_of(spec):
    label, cmd, opts = (spec.split("|") + ["", ""])[:3]
    if cmd in ("random", "greedy"):
        r, out = random.Random(1), []
        for f in fens:
            b = chess.Board(f); l = list(b.legal_moves); r.shuffle(l)
            out.append((max(l, key=lambda m: VAL[b.piece_type_at(m.to_square)] + (8 if m.promotion == 5 else 0)) if cmd == "greedy" else l[0]).uci())
        return out
    words = opts.split(); how = next((w[3:].replace("_", " ") for w in words if w.startswith("go:")), "go")
    def part(k):
        e = Uci(cmd, [w for w in words if not w.startswith("go:")]); return [e.go(f, how)[0] for f in fens[k::3]]
    with ThreadPoolExecutor(3) as ex: parts = list(ex.map(part, range(3)))
    return [parts[i % 3][i // 3] for i in range(len(fens))]

specs = sys.argv[4:]
chosen = {s: moves_of(s) for s in specs}
need = [f for f in fens if f not in cache]
for s in specs:
    for f, m in zip(fens, chosen[s]):
        b = chess.Board(f); b.push_uci(m); g = b.fen()
        if g not in cache and g not in need:
            if b.is_checkmate(): cache[g] = -5000
            elif b.is_game_over(): cache[g] = 0
            else: need.append(g)
def ask(k):
    e = Uci(judge, ["Hash=32"]); return [(f, e.go(f, "go nodes 40000")[1]) for f in need[k::3]]
with ThreadPoolExecutor(3) as ex:
    for part in ex.map(ask, range(3)): cache.update(part)
json.dump(cache, open(cache_path, "w"))
print(f"{len(fens)} positions; cost of the moves played, as a share of a full win")
for s in specs:
    loss = []
    for f, m in zip(fens, chosen[s]):
        b = chess.Board(f); b.push_uci(m); loss.append(max(0, win(cache[f]) - win(-cache[b.fen()])))
    n = len(loss); mean = sum(loss) / n; sd = (sum((x - mean) ** 2 for x in loss) / n) ** 0.5 / n ** 0.5
    print(f"  {s.split('|')[0]:26s} average {100 * mean:5.1f}% +-{100 * sd:.1f}   blunders over 20%: {100 * sum(x > .2 for x in loss) / n:4.0f}%   good (under 3%): {100 * sum(x < .03 for x in loss) / n:4.0f}%")
