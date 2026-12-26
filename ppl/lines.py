"""Print the Belief score and the stance score of each sentence in a text file.

    python3 -m ppl.lines FILE

Columns, with a tab between them: sentence, Belief 0-1, stance 0-1, known words. "Known" counts the words with
a King James Version weight. A sentence with 0 known words gets "no number". Scores text, never a person.
Not a fact check. The word library (words/) is not used. Standard library only.
"""

import re
import sys
from pathlib import Path

from .belief import belief_score
from .stance import stance_score

HEAD = "Scores text, never a person"
_END = re.compile(r"(?<=[.!?])[\"\u201d\u2019)]*\s+|\n+")


def rows(text):
    """[(sentence, Belief or None, stance or None, known words)]"""
    out = []
    for part in _END.split(text):
        sentence = " ".join(part.split())
        if not sentence:
            continue
        b = belief_score(sentence)
        known = b["known"]
        out.append((sentence, b["score"] if known else None, stance_score(sentence)["score"] if known else None, known))
    return out


def main(argv):
    if len(argv) != 1:
        print("use: python3 -m ppl.lines FILE", file=sys.stderr)
        return 2
    try:
        text = Path(argv[0]).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(f"cannot read the file: {e}", file=sys.stderr)
        return 2
    print(HEAD)
    print("sentence\tbelief\tstance\tknown words")
    for sentence, b, s, known in rows(text):
        print(sentence, *("no number" if x is None else f"{x:.4f}" for x in (b, s)), known, sep="\t")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
