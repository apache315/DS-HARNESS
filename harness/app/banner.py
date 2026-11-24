"""Il nome in grande del benvenuto: lettere 5×5 disegnate qui, rese con mezzi blocchi in 3 righe."""

# Ogni lettera: 5 righe di 5 pixel ("X" acceso). Una riga di testo ne mostra due (▀ sopra, ▄ sotto).
GLYPHS = {
    "K": ["X...X", "X..X.", "XXX..", "X..X.", "X...X"],
    "D": ["XXXX.", "X...X", "X...X", "X...X", "XXXX."],
    "A": [".XXX.", "X...X", "XXXXX", "X...X", "X...X"],
    "G": [".XXXX", "X....", "X..XX", "X...X", ".XXX."],
    "E": ["XXXXX", "X....", "XXXX.", "X....", "XXXXX"],
    "N": ["X...X", "XX..X", "X.X.X", "X..XX", "X...X"],
    "T": ["XXXXX", "..X..", "..X..", "..X..", "..X.."],
    "S": [".XXXX", "X....", ".XXX.", "....X", "XXXX."],
    "-": [".....", ".....", ".XXX.", ".....", "....."],
    " ": [".....", ".....", ".....", ".....", "....."],
}
HALF = {(True, True): "█", (True, False): "▀", (False, True): "▄", (False, False): " "}


def logo(text: str = "KDD-AGENTS") -> list[str]:
    """Tre righe di testo, tutte della stessa larghezza (5 colonne per lettera, 1 di spazio)."""
    rows = [" ".join(GLYPHS[c][r] for c in text.upper()) for r in range(5)] + [""]
    rows[5] = "." * len(rows[0])
    return [
        "".join(HALF[(a == "X", b == "X")] for a, b in zip(rows[i], rows[i + 1], strict=True))
        for i in (0, 2, 4)
    ]
