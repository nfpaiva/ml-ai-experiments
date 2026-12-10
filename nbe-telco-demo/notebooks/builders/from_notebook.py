"""Write (or refresh) the builder script of a notebook from the notebook itself.

    python notebooks/builders/from_notebook.py notebooks/part_08_unresolved_fault.ipynb

The builder is the text source of a notebook: markdown and code cells in order, no outputs.
Edit the builder, run it to write the notebook, then execute the notebook (see README.md here).
Use this script only when a notebook was edited directly and its builder must catch up.
"""
import sys
from pathlib import Path

import nbformat as nbf

HEAD = '''"""Builds notebooks/{name}.ipynb. Then execute it:

    python notebooks/builders/{stem}.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/{name}.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\\n")))
'''
TAIL = '''
nb = nbf.v4.new_notebook(cells=cells, metadata={{"kernelspec": {{"display_name": "Python 3", "language": "python", "name": "python3"}}}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "{name}.ipynb")
'''


def literal(text):
    """A raw triple-quoted string when the text allows it, else repr()."""
    if '"""' in text or text.endswith("\\") or text.endswith('"') or text != text.strip("\n"):
        return repr(text)
    return 'r"""\n' + text + '\n"""'


def main(path):
    path = Path(path)
    nb = nbf.read(path, as_version=4)
    out = [HEAD.format(name=path.stem, stem="make_" + path.stem)]
    for c in nb.cells:
        if c.cell_type in ("markdown", "code"):
            out.append(f"\n{'md' if c.cell_type == 'markdown' else 'code'}({literal(c.source)})\n")
    out.append(TAIL.format(name=path.stem))
    target = Path(__file__).with_name(f"make_{path.stem}.py")
    target.write_text("".join(out), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
