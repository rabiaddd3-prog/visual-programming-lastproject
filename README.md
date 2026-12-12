# Environmental Sound Classification on ESC-50

Visual Programming final project: classifying the 50 everyday sound classes of ESC-50 with two
classical machine learning models (Random Forest, SVM) and two deep learning models (a CNN trained from
scratch and a fine-tuned Audio Spectrogram Transformer), on Google Colab.

| Folder | Content |
|---|---|
| `notebooks/esc50_sound_classification.ipynb` | the simulation file (run this on Colab) |
| `notebooks/esc50_sound_classification.py` | the same notebook as a script (cells marked `# %%`) |
| `report/` | Springer LNCS report (`main.tex`, `pipeline.tex`, `references.bib`) |
| `slides/` | Beamer slides (`slides.tex`, `slides.pdf`) and the video script (`VIDEO_SCRIPT.md`) |
| `tools/` | notebook builder and the script that turns results into LaTeX |
| `results/` | outputs of the Colab run (unzipped `esc50_outputs.zip`) |
| `data/` | local copy of ESC-50 (not committed) |

## Running on Google Colab
1. Open the `.ipynb` in Colab and select **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all.** The notebook downloads ESC-50 (~600 MB) itself. A full run takes about
   45-60 minutes (most of it is fine-tuning AST five times).
3. At the end the browser downloads `esc50_outputs.zip` (figures, metrics, tables) and a Gradio demo
   opens below the last cell.

## Updating the report from a Colab run
```
unzip esc50_outputs.zip -d results
python tools/report_numbers.py
cd report && latexmk -pdf main.tex
```

## Editing the notebook
Edit the `.py` file, then rebuild the notebook: `python tools/build_notebook.py notebooks/esc50_sound_classification.py`.
For a quick local smoke test set `ESC_QUICK=1` (8 clips per class, one fold, 1-2 epochs, tiny random AST).

Dataset: ESC-50 (K. J. Piczak, ACM Multimedia 2015), https://github.com/karolpiczak/ESC-50, CC BY-NC 3.0.
