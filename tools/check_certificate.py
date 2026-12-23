"""Check a fortress certificate with python-chess, a separate implementation of the rules (pip install chess).

usage: check_certificate.py FILE     where FILE was written by Arbor's "prove N FILE" command
"""
import sys
import chess

lines = open(sys.argv[1]).read().splitlines()
defender = chess.WHITE if lines[0] == "white" else chess.BLACK
name = lambda b: " ".join(b.fen(en_passant="legal").split()[:4])
entries = [(chess.Board(l.split(" | ")[0]), l.split(" | ")[1]) for l in lines[1:]]
inside = {name(b) for b, _ in entries}
moves = 0
for board, reply in entries:
    if board.is_checkmate():
        assert board.turn != defender, f"defender is mated: {board.fen()}"
        continue
    if board.is_stalemate() or board.is_insufficient_material() or board.occupied_co[not defender].bit_count() == 1:
        continue
    for m in [chess.Move.from_uci(reply)] if board.turn == defender else list(board.legal_moves):
        assert m in board.legal_moves, f"illegal reply {m}: {board.fen()}"
        board.push(m)
        assert name(board) in inside, f"{m} leaves the set: {board.fen()}"
        board.pop()
        moves += 1
print(f"valid: {len(entries)} positions, {moves} moves followed, {lines[0]} cannot lose {entries[0][0].fen()}")
