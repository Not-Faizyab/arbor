"""Ask a UCI engine about positions that are proven draws, and count how often it sees a win.

usage: ask_engine.py ENGINE FILE COUNT NODES [WORKERS]
FILE has lines "FEN | side that holds | closed set size", as written by tools/mine.
"""
import random, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

engine, path, count, nodes = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 2
rows = [[x.strip() for x in line.split("|")] for line in open(path) if line.count("|") == 2]
random.Random(1).shuffle(rows)
rows = rows[:count]

def ask(part):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    out = []
    for fen, holds, _ in part:
        p.stdin.write(f"ucinewgame\nposition fen {fen}\ngo nodes {nodes}\n"); p.stdin.flush()
        score = None
        while not (line := p.stdout.readline()).startswith("bestmove"):
            if not line: raise RuntimeError("engine stopped")
            if m := re.search(r"score (cp|mate) (-?\d+)", line):
                score = int(m[2]) if m[1] == "cp" else (100000 if int(m[2]) > 0 else -100000)
        attacker = "black" if holds == "white" else "white"
        mover = "white" if fen.split()[1] == "w" else "black"
        out.append((score if mover == attacker else -score, fen))  # from the attacker's side
    p.stdin.write("quit\n"); p.stdin.flush()
    return out

with ThreadPoolExecutor(workers) as ex:
    results = [r for part in ex.map(ask, [rows[i::workers] for i in range(workers)]) for r in part]
n = len(results)
print(f"{n} proven draws, {nodes} positions searched on each")
for limit, words in ((100, "at least 1 pawn"), (200, "at least 2 pawns"), (300, "at least 3 pawns"), (500, "at least 5 pawns"), (50000, "forced mate")):
    k = sum(s >= limit for s, _ in results)
    print(f"  sees an advantage of {words:18s}: {k:4d}  ({100 * k / n:.0f}%)")
print("worst:", *(f"{s / 100:+.2f}  {fen}" for s, fen in sorted(results, reverse=True)[:3]), sep="\n  ")
