"""Write tuned values into src/params.h.   usage: apply_params.py TUNED_FILE   (as written by tools/tune)"""
import pathlib, re, sys

path = pathlib.Path(__file__).resolve().parent.parent / "src" / "params.h"
text = path.read_text()
for line in open(sys.argv[1]):
    name, value = line.split()
    text, n = re.subn(rf"(X\({name}, )-?\d+(, )", rf"\g<1>{round(float(value))}\g<2>", text)
    if n != 1:
        sys.exit(f"{name} not found in {path}")
path.write_text(text)
