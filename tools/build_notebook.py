"""Convert the percent-format script (# %% cells) into a Jupyter notebook.

Usage: python tools/build_notebook.py notebooks/esc50_sound_classification.py
"""
import sys
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

src_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else src_path[:-3] + '.ipynb'
cells, kind, buf = [], None, []


def flush():
    text = '\n'.join(buf).strip('\n')
    if kind == 'markdown':
        cells.append(new_markdown_cell('\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in text.splitlines())))
    elif kind == 'code' and text:
        cells.append(new_code_cell(text))


for line in open(src_path, encoding='utf-8').read().splitlines():
    if line.startswith('# %%'):
        flush()
        kind, buf = ('markdown' if '[markdown]' in line else 'code'), []
    else:
        buf.append(line)
flush()

nb = new_notebook(cells=cells)
nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
               'language_info': {'name': 'python'}, 'accelerator': 'GPU',
               'colab': {'provenance': [], 'gpuType': 'T4'}}
nbformat.write(nb, out_path)
print(f'{out_path}: {len(cells)} cells')
