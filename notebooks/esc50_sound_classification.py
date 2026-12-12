# %% [markdown]
# # Environmental Sound Classification on ESC-50
# ### Two classical machine learning models vs. two deep learning models
#
# This notebook is the simulation file of the project. It runs end to end on Google Colab
# (Runtime → Change runtime type → **T4 GPU**) and produces every figure and table used in the report.
#
# **Dataset.** ESC-50 (K. J. Piczak, ACM Multimedia 2015): 2,000 five-second clips, 50 classes,
# 40 clips per class, grouped into 5 major categories and pre-arranged into 5 folds.
# Link: https://github.com/karolpiczak/ESC-50 (license CC BY-NC 3.0).
#
# **Models.**
#
# | Family | Model | Input |
# |---|---|---|
# | ML-1 | Random Forest | 210 hand-crafted audio features (MFCC, deltas, spectral statistics) |
# | ML-2 | Support Vector Machine (RBF) | the same 210 features |
# | DL-1 | Convolutional neural network trained from scratch | log-mel spectrogram |
# | DL-2 | Audio Spectrogram Transformer (AST), AudioSet-pretrained, fine-tuned | log-mel filterbank |
#
# **Protocol.** The official 5-fold cross-validation: each fold is the test set once, the other four
# train the model. Every clip therefore receives exactly one *out-of-fold* prediction from a model that
# never saw it, and all metrics below are computed on those 2,000 predictions.
#
# **Pipeline.** download → load & resample to 16 kHz → features (hand-crafted / log-mel / filterbank)
# → 4 models × 5 folds → metrics, confusion matrices, ROC → explainability (Grad-CAM, t-SNE)
# → efficiency → comparison with published work → interactive demo.

# %% [markdown]
# ## 1. Setup

# %%
import os, sys, subprocess

IN_COLAB = 'google.colab' in sys.modules
QUICK = os.environ.get('ESC_QUICK', '0') == '1'   # small smoke-test mode, used only for local testing
if IN_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gradio'], check=False)

import time, json, math, random, pickle, zipfile, shutil, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_curve, auc, roc_auc_score)
from sklearn.manifold import TSNE
from transformers import ASTFeatureExtractor, ASTForAudioClassification, ASTConfig

warnings.filterwarnings('ignore')

SEED = 42
def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_all()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_ROOT = os.environ.get('ESC_DATA', 'data')
OUT = os.environ.get('ESC_OUT', 'outputs')
FIG = os.path.join(OUT, 'figures')
os.makedirs(FIG, exist_ok=True)

SR = 16000                      # all models work at 16 kHz (the AST checkpoint expects it)
CLIP = 5 * SR
FOLDS = [1] if QUICK else [1, 2, 3, 4, 5]
CNN_EPOCHS = 2 if QUICK else 60
AST_EPOCHS = 1 if QUICK else 4
AST_NAME = 'MIT/ast-finetuned-audioset-10-10-0.4593'
MODELS = ['Random Forest', 'SVM', 'CNN', 'AST']
PALETTE = dict(zip(MODELS, ['#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']))

plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
def savefig(name):
    plt.savefig(os.path.join(FIG, name), bbox_inches='tight')
    plt.show()

print(f'device={DEVICE}  torch={torch.__version__}  quick={QUICK}  colab={IN_COLAB}')
if DEVICE == 'cuda':
    print(torch.cuda.get_device_name(0))

# %% [markdown]
# ## 2. Download and load ESC-50

# %%
ESC_DIR = os.path.join(DATA_ROOT, 'ESC-50-master')
if not os.path.isdir(ESC_DIR):
    os.makedirs(DATA_ROOT, exist_ok=True)
    zip_path = os.path.join(DATA_ROOT, 'esc50.zip')
    print('Downloading ESC-50 (~600 MB) ...')
    urllib.request.urlretrieve('https://github.com/karolpiczak/ESC-50/archive/master.zip', zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_ROOT)
    os.remove(zip_path)

meta = pd.read_csv(os.path.join(ESC_DIR, 'meta', 'esc50.csv'))
CLASSES = meta.drop_duplicates('target').sort_values('target')['category'].tolist()
CATEGORIES = ['Animals', 'Natural soundscapes & water', 'Human, non-speech',
              'Interior/domestic', 'Exterior/urban']
if QUICK:
    meta = meta.groupby('target').sample(8, random_state=SEED).reset_index(drop=True)
meta['major'] = meta['target'] // 10          # classes 0-9, 10-19, ... form the five major categories
N = len(meta)
y_all = meta['target'].values
folds = meta['fold'].values
major = meta['major'].values

def load_clip(fname):
    y, _ = librosa.load(os.path.join(ESC_DIR, 'audio', fname), sr=SR, mono=True)
    y = np.pad(y, (0, max(0, CLIP - len(y))))[:CLIP]
    return y.astype(np.float32)

t0 = time.time()
waves = np.stack([load_clip(f) for f in meta['filename']])
print(f'{N} clips loaded and resampled to {SR} Hz in {time.time() - t0:.0f}s, array {waves.shape}')

summary = pd.crosstab(meta['major'].map(dict(enumerate(CATEGORIES))), meta['fold'])
summary.index.name = 'major category'
summary

# %% [markdown]
# ## 3. Feature extraction
#
# Three representations are built once and reused by every fold:
#
# * **Log-mel spectrogram** (128 mel bands × 251 frames, 64 ms window, 20 ms hop) for the CNN.
# * **Hand-crafted vector** (210 values per clip) for Random Forest and SVM: mean and standard deviation of
#   40 MFCCs and their deltas, spectral centroid, bandwidth, roll-off, flatness, zero-crossing rate, RMS energy,
#   7-band spectral contrast and 12 chroma bins.
# * **AST filterbank** (1024 frames × 128 bins, the clip zero-padded to the 10 s the checkpoint was trained on).

# %%
mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=320,
                                              n_mels=128, f_min=20, f_max=8000)
with torch.no_grad():
    mel = torch.cat([mel_tf(torch.from_numpy(waves[i:i + 200])) for i in range(0, N, 200)])
logmel = (10 * torch.log10(mel + 1e-10)).numpy().astype(np.float32)     # (N, 128, 251)
print('log-mel', logmel.shape)

def handcrafted(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    frames = [librosa.feature.spectral_centroid(S=S, sr=SR), librosa.feature.spectral_bandwidth(S=S, sr=SR),
              librosa.feature.spectral_rolloff(S=S, sr=SR), librosa.feature.spectral_flatness(S=S),
              librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=512),
              librosa.feature.rms(S=S, frame_length=1024),
              librosa.feature.spectral_contrast(S=S, sr=SR),
              librosa.feature.chroma_stft(S=S ** 2, sr=SR)]
    parts = [mfcc, delta] + frames
    return np.concatenate([np.r_[p.mean(1), p.std(1)] for p in parts]).astype(np.float32)

t0 = time.time()
X_hand = np.stack([handcrafted(w) for w in waves])
X_hand = np.nan_to_num(X_hand)
print(f'hand-crafted features {X_hand.shape} in {time.time() - t0:.0f}s')

ast_fe = ASTFeatureExtractor() if QUICK else ASTFeatureExtractor.from_pretrained(AST_NAME)
t0 = time.time()
fbank = np.concatenate([ast_fe(list(waves[i:i + 100]), sampling_rate=SR, return_tensors='np')['input_values']
                        for i in range(0, N, 100)]).astype(np.float16)
print(f'AST filterbank {fbank.shape} in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 4. Exploring the data
# One clip from each major category, as waveform and as log-mel spectrogram: the "image" the CNN looks at.

# %%
examples = ['dog', 'rain', 'crying_baby', 'clock_tick', 'siren']
fig, axes = plt.subplots(5, 2, figsize=(12, 11), gridspec_kw={'width_ratios': [1, 1.25]})
for row, (cat, name) in enumerate(zip(CATEGORIES, examples)):
    candidates = np.where(meta['category'].values == name)[0]
    i = candidates[0] if len(candidates) else np.where(major == row)[0][0]
    t = np.arange(CLIP) / SR
    axes[row, 0].plot(t, waves[i], lw=0.4, color='#264653')
    axes[row, 0].set_title(f'{cat}: "{meta.category[i]}" (waveform)', fontsize=9, loc='left')
    axes[row, 0].set_xlim(0, 5); axes[row, 0].set_ylabel('amplitude')
    img = librosa.display.specshow(logmel[i], sr=SR, hop_length=320, x_axis='time', y_axis='mel',
                                   fmin=20, fmax=8000, ax=axes[row, 1], cmap='magma')
    axes[row, 1].set_title('log-mel spectrogram', fontsize=9, loc='left')
    if row < 4:
        axes[row, 0].set_xlabel(''); axes[row, 1].set_xlabel('')
fig.subplots_adjust(hspace=0.6)
fig.colorbar(img, ax=axes[:, 1], format='%+.0f dB', shrink=0.6)
savefig('fig01_examples.png')

# %%
mel_freqs = librosa.mel_frequencies(n_mels=130, fmin=20, fmax=8000)[1:-1]
profile = logmel.mean(axis=2)                                # average energy per mel band, per clip
plt.figure(figsize=(8, 4))
for c, cat in enumerate(CATEGORIES):
    plt.plot(mel_freqs, profile[major == c].mean(0), label=cat, lw=2)
plt.xscale('log'); plt.xlabel('frequency (Hz)'); plt.ylabel('mean log-mel energy (dB)')
plt.title('Average spectral profile of the five major categories')
plt.legend(fontsize=8); plt.grid(alpha=0.3, which='both')
savefig('fig02_category_profiles.png')

# %% [markdown]
# ## 5. Classical machine learning: Random Forest and SVM

# %%
results = {}          # name -> dict(proba, fold_acc, train_s, infer_ms, size_mb)
final_models = {}     # the models trained in the last fold, kept for the demo

def model_size_mb(obj):
    if isinstance(obj, nn.Module):
        return sum(p.numel() for p in obj.parameters()) * 4 / 1e6
    return len(pickle.dumps(obj)) / 1e6

def run_sklearn(name, make_model, X):
    proba = np.full((N, 50), np.nan); fold_acc = []; train_s = 0.0; infer_s = 0.0; n_infer = 0
    for f in FOLDS:
        tr, te = folds != f, folds == f
        model = make_model()
        t0 = time.time(); model.fit(X[tr], y_all[tr]); train_s += time.time() - t0
        t0 = time.time(); p = model.predict_proba(X[te]); infer_s += time.time() - t0; n_infer += te.sum()
        full = np.zeros((te.sum(), 50)); full[:, model.classes_] = p
        proba[te] = full
        fold_acc.append(accuracy_score(y_all[te], full.argmax(1)))
        print(f'  {name} fold {f}: accuracy {fold_acc[-1]:.3f}')
    final_models[name] = model
    results[name] = dict(proba=proba, fold_acc=fold_acc, train_s=train_s / len(FOLDS),
                         infer_ms=1000 * infer_s / n_infer, size_mb=model_size_mb(model))

run_sklearn('Random Forest',
            lambda: RandomForestClassifier(n_estimators=500, max_features='sqrt', n_jobs=-1, random_state=SEED),
            X_hand)
run_sklearn('SVM',
            lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma='scale', probability=True, random_state=SEED)),
            X_hand)

# %% [markdown]
# ## 6. Deep learning 1: CNN on log-mel spectrograms (trained from scratch)
#
# Four convolutional blocks (32 → 64 → 128 → 256 filters, two 3×3 convolutions with batch normalisation each,
# 2×2 average pooling), then mean over frequency, mean + max over time, dropout and a linear layer.
# Training: AdamW, one-cycle learning-rate schedule, 60 epochs, batch 32, with SpecAugment
# (random frequency and time masks), random time shift and mixup. The test fold is never used to choose
# anything: the model of the last epoch is evaluated.

# %%
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
    def forward(self, x):
        return F.avg_pool2d(self.net(x), 2)

class SoundCNN(nn.Module):
    def __init__(self, n_classes=50):
        super().__init__()
        self.blocks = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 256))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(256, n_classes)
    def embed(self, x):
        x = self.blocks(x).mean(dim=2)                  # average over frequency
        return x.max(dim=-1)[0] + x.mean(dim=-1)        # max + mean over time
    def forward(self, x):
        return self.fc(self.drop(self.embed(x)))

freq_mask = torchaudio.transforms.FrequencyMasking(24, iid_masks=True)
time_mask = torchaudio.transforms.TimeMasking(50, iid_masks=True)
LOGMEL = torch.from_numpy(logmel).to(DEVICE)
use_amp = DEVICE == 'cuda'

def cnn_predict(model, x, mu, sd, bs=64):
    model.eval(); probs, embs = [], []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=use_amp):
        for i in range(0, len(x), bs):
            xb = ((x[i:i + bs] - mu) / sd).unsqueeze(1)
            e = model.embed(xb)
            probs.append(F.softmax(model.fc(e).float(), 1).cpu()); embs.append(e.float().cpu())
    return torch.cat(probs).numpy(), torch.cat(embs).numpy()

def train_cnn(fold, epochs=CNN_EPOCHS, bs=32):
    seed_all(SEED + fold)
    tr = np.where(folds != fold)[0]; te = np.where(folds == fold)[0]
    mu, sd = LOGMEL[tr].mean(), LOGMEL[tr].std()
    model = SoundCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    y_t = torch.from_numpy(y_all).to(DEVICE)
    history = []
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(tr); total = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = ((LOGMEL[idx] - mu) / sd).unsqueeze(1)
            xb = torch.roll(xb, shifts=np.random.randint(xb.shape[-1]), dims=-1)
            xb = time_mask(freq_mask(xb))
            yb = y_t[idx]
            lam = float(np.random.beta(0.4, 0.4)); mix = torch.randperm(len(idx), device=DEVICE)
            xb = lam * xb + (1 - lam) * xb[mix]
            with torch.autocast(DEVICE, enabled=use_amp):
                out = model(xb)
                loss = lam * F.cross_entropy(out, yb) + (1 - lam) * F.cross_entropy(out, yb[mix])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(idx)
        p, _ = cnn_predict(model, LOGMEL[te], mu, sd)
        history.append(dict(epoch=ep + 1, loss=total / len(tr), acc=accuracy_score(y_all[te], p.argmax(1))))
    return model, (mu, sd), history

cnn_proba = np.full((N, 50), np.nan); cnn_emb = np.full((N, 256), np.nan)
cnn_fold_acc, cnn_hist = [], {}; cnn_train_s = 0.0; cnn_infer_s = 0.0; n_infer = 0
for f in FOLDS:
    t0 = time.time(); model, norm, hist = train_cnn(f); cnn_train_s += time.time() - t0
    te = folds == f
    t0 = time.time(); p, e = cnn_predict(model, LOGMEL[te], *norm); cnn_infer_s += time.time() - t0; n_infer += te.sum()
    cnn_proba[te], cnn_emb[te] = p, e
    cnn_fold_acc.append(accuracy_score(y_all[te], p.argmax(1))); cnn_hist[f] = hist
    print(f'  CNN fold {f}: accuracy {cnn_fold_acc[-1]:.3f}  (training {cnn_train_s:.0f}s so far)')
final_models['CNN'] = (model, norm)
results['CNN'] = dict(proba=cnn_proba, fold_acc=cnn_fold_acc, train_s=cnn_train_s / len(FOLDS),
                      infer_ms=1000 * cnn_infer_s / n_infer, size_mb=model_size_mb(model))

# %% [markdown]
# ## 7. Deep learning 2: Audio Spectrogram Transformer (transfer learning)
#
# AST (Gong et al., Interspeech 2021) cuts the filterbank into 16×16 patches and feeds them to a
# Vision-Transformer encoder. The checkpoint `MIT/ast-finetuned-audioset-10-10-0.4593` was pretrained on
# ImageNet and AudioSet; here its 527-class head is replaced by a new 50-class head and the whole network
# is fine-tuned for 4 epochs per fold (AdamW, 3e-5 for the encoder, 1e-3 for the new head,
# linear decay, mixed precision, frequency/time masking).

# %%
FBANK = torch.from_numpy(fbank)            # kept on the CPU (float16), moved to the GPU batch by batch

def make_ast():
    if QUICK:   # tiny randomly initialised AST: only checks that the code runs, no download
        return ASTForAudioClassification(ASTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                                   intermediate_size=128, num_labels=50))
    return ASTForAudioClassification.from_pretrained(AST_NAME, num_labels=50, ignore_mismatched_sizes=True)

def mask_fbank(x):                          # x: (B, time, freq)
    x = x.transpose(1, 2).unsqueeze(1)
    x = time_mask(freq_mask(x))
    return x.squeeze(1).transpose(1, 2)

def ast_predict(model, idx, bs=32):
    model.eval(); probs, embs = [], []
    with torch.no_grad(), torch.autocast(DEVICE, enabled=use_amp):
        for i in range(0, len(idx), bs):
            xb = FBANK[idx[i:i + bs]].to(DEVICE).float()
            pooled = model.audio_spectrogram_transformer(xb).pooler_output
            probs.append(F.softmax(model.classifier(pooled).float(), 1).cpu()); embs.append(pooled.float().cpu())
    return torch.cat(probs).numpy(), torch.cat(embs).numpy()

def train_ast(fold, epochs=AST_EPOCHS, bs=12):
    seed_all(SEED + fold)
    tr = np.where(folds != fold)[0]; te = np.where(folds == fold)[0]
    model = make_ast().to(DEVICE)
    head = list(model.classifier.parameters()); head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{'params': body, 'lr': 3e-5}, {'params': head, 'lr': 1e-3}], weight_decay=1e-2)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler(enabled=use_amp)
    history = []
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(tr); total = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = mask_fbank(FBANK[idx].to(DEVICE).float())
            yb = torch.from_numpy(y_all[idx]).to(DEVICE)
            with torch.autocast(DEVICE, enabled=use_amp):
                loss = F.cross_entropy(model(input_values=xb).logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(idx)
        p, _ = ast_predict(model, te)
        history.append(dict(epoch=ep + 1, loss=total / len(tr), acc=accuracy_score(y_all[te], p.argmax(1))))
        print(f'    AST fold {fold} epoch {ep + 1}: loss {history[-1]["loss"]:.3f}  test-fold acc {history[-1]["acc"]:.3f}')
    return model, history

ast_proba = np.full((N, 50), np.nan); ast_emb = np.full((N, 768 if not QUICK else 64), np.nan)
ast_fold_acc, ast_hist = [], {}; ast_train_s = 0.0; ast_infer_s = 0.0; n_infer = 0
for f in FOLDS:
    t0 = time.time(); model, hist = train_ast(f); ast_train_s += time.time() - t0
    te = np.where(folds == f)[0]
    t0 = time.time(); p, e = ast_predict(model, te); ast_infer_s += time.time() - t0; n_infer += len(te)
    ast_proba[te], ast_emb[te] = p, e
    ast_fold_acc.append(accuracy_score(y_all[te], p.argmax(1))); ast_hist[f] = hist
    print(f'  AST fold {f}: accuracy {ast_fold_acc[-1]:.3f}')
    if f != FOLDS[-1]:
        del model; torch.cuda.empty_cache()
final_models['AST'] = model
results['AST'] = dict(proba=ast_proba, fold_acc=ast_fold_acc, train_s=ast_train_s / len(FOLDS),
                      infer_ms=1000 * ast_infer_s / n_infer, size_mb=model_size_mb(model))

# %% [markdown]
# ## 8. Results: accuracy, precision, recall, F1 and AUC
#
# Precision, recall and F1 are macro-averaged over the 50 classes; AUC is one-vs-rest
# (macro and micro average). "Accuracy (fold mean ± std)" shows how stable each model is across the 5 folds.

# %%
mask = np.isin(folds, FOLDS)
y_true = y_all[mask]
present = np.unique(y_true)
Y_bin = label_binarize(y_true, classes=np.arange(50))

rows = []
for name in MODELS:
    p = results[name]['proba'][mask]; y_pred = p.argmax(1)
    P, R, F1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    rows.append({'Model': name,
                 'Accuracy': accuracy_score(y_true, y_pred),
                 'Accuracy (fold mean ± std)': f"{np.mean(results[name]['fold_acc']):.3f} ± {np.std(results[name]['fold_acc']):.3f}",
                 'Precision': P, 'Recall': R, 'F1-score': F1,
                 'AUC (macro)': roc_auc_score(Y_bin[:, present], p[:, present], average='macro'),
                 'AUC (micro)': roc_auc_score(Y_bin[:, present], p[:, present], average='micro')})
metrics = pd.DataFrame(rows).set_index('Model')
metrics.to_csv(os.path.join(OUT, 'metrics.csv'))
with open(os.path.join(OUT, 'metrics_table.tex'), 'w') as fh:
    fh.write(metrics.drop(columns='Accuracy (fold mean ± std)').to_latex(float_format='%.3f'))
metrics.style.format(precision=3).background_gradient(cmap='Greens', subset=['Accuracy', 'F1-score'])

# %%
melted = metrics[['Accuracy', 'Precision', 'Recall', 'F1-score']].reset_index().melt('Model', var_name='metric')
plt.figure(figsize=(9, 4))
ax = sns.barplot(data=melted, x='metric', y='value', hue='Model', palette=PALETTE)
for cont in ax.containers:
    ax.bar_label(cont, fmt='%.2f', fontsize=7, padding=1)
plt.ylim(0, 1.08); plt.ylabel('score'); plt.xlabel('')
plt.title('Classification metrics of the four models (5-fold out-of-fold predictions)')
plt.legend(ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1))
savefig('fig03_metrics_bar.png')

# %% [markdown]
# ## 9. Confusion matrices
# First at the level of the five major categories (all models side by side), then the full 50 × 50 matrix of each model.

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
short = ['Animals', 'Natural', 'Human', 'Interior', 'Exterior']
for ax, name in zip(axes, MODELS):
    y_pred = results[name]['proba'][mask].argmax(1)
    cm = confusion_matrix(major[mask], y_pred // 10, labels=range(5), normalize='true')
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=short, yticklabels=short, annot_kws={'size': 8})
    ax.set_title(name); ax.set_xlabel('predicted'); ax.set_ylabel('true' if name == MODELS[0] else '')
    ax.tick_params(axis='x', rotation=45)
plt.suptitle('Confusion matrices at major-category level (row-normalised)', y=1.03)
savefig('fig04_confusion_categories.png')

# %%
for k, name in enumerate(MODELS):
    y_pred = results[name]['proba'][mask].argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=range(50), normalize='true')
    plt.figure(figsize=(13, 11))
    sns.heatmap(cm, cmap='viridis', vmin=0, vmax=1, xticklabels=CLASSES, yticklabels=CLASSES,
                cbar_kws={'label': 'fraction of true class'})
    plt.xticks(fontsize=6); plt.yticks(fontsize=6)
    plt.title(f'{name}: 50-class confusion matrix (accuracy {metrics.loc[name, "Accuracy"]:.3f})')
    plt.xlabel('predicted class'); plt.ylabel('true class')
    savefig(f'fig05_confusion_{k + 1}_{name.lower().replace(" ", "_")}.png')

# %% [markdown]
# ## 10. ROC curves
# One-vs-rest ROC curves. For each model: micro and macro average over the 50 classes and one curve per
# major category (category score = sum of the probabilities of its 10 classes).

# %%
def macro_roc(Yb, p, cols):
    grid = np.linspace(0, 1, 501); tprs = []
    for c in cols:
        fpr, tpr, _ = roc_curve(Yb[:, c], p[:, c]); tprs.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(tprs, axis=0)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, name in zip(axes.ravel(), MODELS):
    p = results[name]['proba'][mask]
    fpr, tpr, _ = roc_curve(Y_bin[:, present].ravel(), p[:, present].ravel())
    ax.plot(fpr, tpr, color='k', lw=2.2, label=f'micro-average (AUC {auc(fpr, tpr):.3f})')
    g, mt = macro_roc(Y_bin, p, present)
    ax.plot(g, mt, color='k', ls='--', lw=1.8, label=f'macro-average (AUC {auc(g, mt):.3f})')
    p_major = p.reshape(len(p), 5, 10).sum(axis=2)
    for c, cat in enumerate(CATEGORIES):
        fpr, tpr, _ = roc_curve(major[mask] == c, p_major[:, c])
        ax.plot(fpr, tpr, lw=1.2, label=f'{cat} ({auc(fpr, tpr):.3f})')
    ax.plot([0, 1], [0, 1], color='grey', lw=0.8, ls=':')
    ax.set_title(name); ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate')
    ax.legend(fontsize=7, loc='lower right')
plt.suptitle('One-vs-rest ROC curves', y=1.0)
plt.tight_layout()
savefig('fig06_roc_per_model.png')

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
for name in MODELS:
    p = results[name]['proba'][mask]
    fpr, tpr, _ = roc_curve(Y_bin[:, present].ravel(), p[:, present].ravel())
    for ax in (a1, a2):
        ax.plot(fpr, tpr, lw=2, color=PALETTE[name], label=f'{name} (AUC {auc(fpr, tpr):.3f})')
a1.plot([0, 1], [0, 1], color='grey', ls=':'); a1.set_title('Micro-average ROC, all models')
a2.set_xlim(0, 0.1); a2.set_ylim(0.5, 1.0); a2.set_title('Zoom: false positive rate ≤ 0.1')
for ax in (a1, a2):
    ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate'); ax.legend(fontsize=8, loc='lower right')
savefig('fig07_roc_comparison.png')

# %% [markdown]
# ## 11. Which sounds are hard? Per-class F1 and the most confused pairs

# %%
f1_per_class = pd.DataFrame({name: precision_recall_fscore_support(
    y_true, results[name]['proba'][mask].argmax(1), labels=range(50), zero_division=0)[2] for name in MODELS},
    index=CLASSES)
order = f1_per_class.mean(axis=1).sort_values().index
plt.figure(figsize=(6, 13))
sns.heatmap(f1_per_class.loc[order], annot=True, fmt='.2f', cmap='RdYlGn', vmin=0, vmax=1,
            annot_kws={'size': 6.5}, cbar_kws={'label': 'F1-score'})
plt.yticks(fontsize=7); plt.title('Per-class F1-score (sorted, hardest first)')
savefig('fig08_f1_per_class.png')

# %%
best = metrics['Accuracy'].idxmax()
pairs = []
for name in MODELS:
    cm = confusion_matrix(y_true, results[name]['proba'][mask].argmax(1), labels=range(50))
    np.fill_diagonal(cm, 0)
    for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:10], cm.shape)):
        pairs.append({'model': name, 'true': CLASSES[i], 'predicted': CLASSES[j], 'count': int(cm[i, j])})
pairs = pd.DataFrame(pairs)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, name in zip(axes, ['CNN', best if best != 'CNN' else 'AST']):
    d = pairs[pairs.model == name].iloc[::-1]
    ax.barh(d['true'] + ' → ' + d['predicted'], d['count'], color=PALETTE[name])
    ax.set_title(f'{name}: 10 most frequent confusions'); ax.set_xlabel('number of clips')
    ax.tick_params(axis='y', labelsize=8)
plt.tight_layout()
savefig('fig09_confused_pairs.png')
pairs[pairs.model == best]

# %% [markdown]
# ## 12. Training curves of the deep models
# Accuracy on the held-out fold after each epoch (monitoring only; no early stopping on the test fold).

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (name, hists) in zip(axes, [('CNN', cnn_hist), ('AST', ast_hist)]):
    for f, h in hists.items():
        h = pd.DataFrame(h)
        ax.plot(h['epoch'], h['acc'], marker='o' if name == 'AST' else None, ms=4, lw=1.2, label=f'fold {f}')
    ax2 = ax.twinx()
    mean_loss = np.mean([[r['loss'] for r in h] for h in hists.values()], axis=0)
    ax2.plot(range(1, len(mean_loss) + 1), mean_loss, color='grey', ls='--', lw=1.2, label='train loss (mean)')
    ax2.set_ylabel('training loss', color='grey')
    ax.set_title(f'{name}: held-out accuracy per epoch'); ax.set_xlabel('epoch'); ax.set_ylabel('accuracy')
    ax.legend(fontsize=7, loc='lower right'); ax.spines['right'].set_visible(True)
plt.tight_layout()
savefig('fig10_training_curves.png')

# %% [markdown]
# ## 13. Explainability
# **Grad-CAM** shows which time-frequency regions of the spectrogram drive the CNN's decision.
# **t-SNE** projects the learned embeddings (CNN: 256-d, AST: 768-d) to 2-D. Each fold has its own trained model
# with its own embedding space, so only the 400 clips of the last test fold, all embedded by the same model, are used.

# %%
cnn_model, (mu, sd) = final_models['CNN']
cnn_model.eval()
feats = {}
hook = cnn_model.blocks[-1].net.register_forward_hook(lambda m, i, o: feats.__setitem__('a', o))
test_last = np.where(folds == FOLDS[-1])[0]
picks = []
for name in ['dog', 'church_bells', 'crying_baby', 'keyboard_typing', 'siren', 'rain']:
    hit = [i for i in test_last if meta.category[i] == name]
    if hit: picks.append(hit[0])
picks = (picks + list(test_last))[:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, i in zip(axes.ravel(), picks):
    x = ((LOGMEL[i:i + 1] - mu) / sd).unsqueeze(1).requires_grad_(False)
    out = cnn_model(x); c = out.argmax(1).item()
    a = feats['a']; a.retain_grad(); cnn_model.zero_grad(); out[0, c].backward()
    w = a.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=logmel.shape[1:], mode='bilinear', align_corners=False)[0, 0].detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    ax.imshow(logmel[i], origin='lower', aspect='auto', cmap='gray')
    ax.imshow(cam, origin='lower', aspect='auto', cmap='jet', alpha=0.45)
    ok = '✓' if c == y_all[i] else '✗'
    ax.set_title(f'true: {meta.category[i]} | CNN: {CLASSES[c]} {ok}', fontsize=9)
    ax.set_xlabel('time frame'); ax.set_ylabel('mel band')
hook.remove()
plt.suptitle('Grad-CAM: where the CNN "listens" (red = most important for the predicted class)', y=1.0)
plt.tight_layout()
savefig('fig11_gradcam.png')

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
last = folds == FOLDS[-1]
for ax, (name, emb) in zip(axes, [('CNN', cnn_emb), ('AST', ast_emb)]):
    e = emb[last]
    z = TSNE(n_components=2, perplexity=min(30, len(e) // 4), init='pca', random_state=SEED).fit_transform(e)
    for c, cat in enumerate(CATEGORIES):
        sel = major[last] == c
        ax.scatter(z[sel, 0], z[sel, 1], s=7, alpha=0.75, label=cat)
    ax.set_title(f'{name} embeddings of test fold {FOLDS[-1]} (t-SNE)'); ax.set_xticks([]); ax.set_yticks([])
axes[1].legend(markerscale=3, fontsize=8, loc='best')
savefig('fig12_tsne.png')

# %% [markdown]
# ## 14. Efficiency: is the most accurate model also practical?

# %%
eff = pd.DataFrame({name: {'Accuracy': metrics.loc[name, 'Accuracy'],
                           'Training time per fold (s)': results[name]['train_s'],
                           'Inference time per clip (ms)': results[name]['infer_ms'],
                           'Model size (MB)': results[name]['size_mb']} for name in MODELS}).T
eff.to_csv(os.path.join(OUT, 'efficiency.csv'))
plt.figure(figsize=(7, 4.5))
for name in MODELS:
    plt.scatter(eff.loc[name, 'Inference time per clip (ms)'], eff.loc[name, 'Accuracy'],
                s=60 + 4 * eff.loc[name, 'Model size (MB)'], color=PALETTE[name], alpha=0.85, edgecolor='k')
    plt.annotate(f"{name}\n{eff.loc[name, 'Model size (MB)']:.1f} MB",
                 (eff.loc[name, 'Inference time per clip (ms)'], eff.loc[name, 'Accuracy']),
                 textcoords='offset points', xytext=(10, -12), fontsize=8)
plt.xscale('log'); plt.ylabel('accuracy')
plt.xlabel(f'inference time per clip, ms (log scale; RF/SVM on CPU, CNN/AST on {DEVICE.upper()}; feature extraction excluded)')
plt.title('Accuracy vs. inference cost (bubble area ∝ model size)')
plt.grid(alpha=0.3, which='both')
savefig('fig13_efficiency.png')
eff.style.format(precision=3)

# %% [markdown]
# ## 15. Comparison with published work on ESC-50
# Reference accuracies (5-fold cross-validation) as reported in each paper; most are also listed in the official ESC-50 repository.

# %%
published = [('Piczak 2015: MFCC+ZCR, SVM', 39.6), ('Piczak 2015: MFCC+ZCR, Random Forest', 44.3),
             ('Piczak 2015: CNN (2 conv + 2 FC)', 64.5), ('Human listeners (Piczak 2015)', 81.3),
             ('Tokozume et al. 2018: EnvNet-v2 + BC learning', 84.9), ('Kong et al. 2020: PANNs CNN14', 94.7),
             ('Gong et al. 2021: AST', 95.6), ('Chen et al. 2022: HTS-AT', 97.0)]
ours = [(f'Ours: {name}', 100 * metrics.loc[name, 'Accuracy']) for name in MODELS]
comp = pd.DataFrame(published + ours, columns=['method', 'accuracy']).sort_values('accuracy')
colors = ['#e76f51' if m.startswith('Ours') else ('#8d99ae' if 'Human' in m else '#264653') for m in comp.method]
plt.figure(figsize=(9, 5))
bars = plt.barh(comp.method, comp.accuracy, color=colors)
plt.bar_label(bars, fmt='%.1f%%', fontsize=8, padding=2)
plt.axvline(81.3, color='#8d99ae', ls='--', lw=1)
plt.xlim(0, 105); plt.xlabel('accuracy on ESC-50 (%)')
plt.title('Our models (orange) vs. published results and human accuracy')
savefig('fig14_literature_comparison.png')
comp.iloc[::-1].reset_index(drop=True)

# %% [markdown]
# ## 16. Save results

# %%
summary_json = {'metrics': metrics.reset_index().to_dict(orient='records'),
                'fold_accuracy': {n: [float(a) for a in results[n]['fold_acc']] for n in MODELS},
                'efficiency': eff.reset_index().rename(columns={'index': 'Model'}).to_dict(orient='records'),
                'top_confusions': pairs.to_dict(orient='records'),
                'device': DEVICE, 'quick': QUICK, 'folds': FOLDS}
with open(os.path.join(OUT, 'results.json'), 'w') as fh:
    json.dump(summary_json, fh, indent=2, default=float)
np.savez_compressed(os.path.join(OUT, 'oof_probabilities.npz'), y=y_all, fold=folds,
                    cnn_embedding=cnn_emb, ast_embedding=ast_emb,
                    **{n.replace(' ', '_'): results[n]['proba'] for n in MODELS})
archive = shutil.make_archive(os.path.join(os.path.dirname(os.path.abspath(OUT)), 'esc50_outputs'), 'zip', OUT)
print('saved', archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)

# %% [markdown]
# ## 17. Interactive demo: "What is this sound?"
# Pick a clip from the last test fold (never seen by these models) or upload your own recording.
# The four models trained on folds 1-4 answer side by side.

# %%
def predict_wave(y):
    y = np.pad(y, (0, max(0, CLIP - len(y))))[:CLIP].astype(np.float32)
    out = {}
    h = np.nan_to_num(handcrafted(y))[None]
    for name in ['Random Forest', 'SVM']:
        m = final_models[name]; p = np.zeros(50); p[m.classes_] = m.predict_proba(h)[0]; out[name] = p
    with torch.no_grad():
        lm = (10 * torch.log10(mel_tf(torch.from_numpy(y)[None]) + 1e-10)).to(DEVICE)
        cm, (mu_, sd_) = final_models['CNN']; cm.eval()
        out['CNN'] = F.softmax(cm(((lm - mu_) / sd_).unsqueeze(1)).float(), 1)[0].cpu().numpy()
        fb = torch.from_numpy(ast_fe([y], sampling_rate=SR, return_tensors='np')['input_values']).to(DEVICE)
        am = final_models['AST']; am.eval()
        out['AST'] = F.softmax(am(input_values=fb).logits.float(), 1)[0].cpu().numpy()
    return y, out

def demo(choice, upload):
    if upload is not None:
        y, _ = librosa.load(upload, sr=SR, mono=True); title = 'your recording'
    else:
        i = int(choice.split(':')[0]); y = waves[i]; title = f'true class: {meta.category[i]}'
    y, probs = predict_wave(y)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    lm = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, fmax=8000))
    librosa.display.specshow(lm, sr=SR, x_axis='time', y_axis='mel', fmax=8000, ax=ax, cmap='magma')
    ax.set_title(title); plt.tight_layout()
    labels = [{CLASSES[k]: float(p[k]) for k in np.argsort(p)[::-1][:5]} for p in (probs[n] for n in MODELS)]
    return (SR, y), fig, *labels

choices = [f'{i}: {meta.category[i]}' for i in test_last]
print('demo function ready;', len(choices), 'clips to choose from')
if IN_COLAB or os.environ.get('ESC_DEMO') == '1':
    import gradio as gr
    with gr.Blocks(title='ESC-50: what is this sound?') as app:
        gr.Markdown('## What is this sound?\nFour models trained on ESC-50 listen to the same clip.')
        with gr.Row():
            pick = gr.Dropdown(choices, value=choices[0], label='clip from the unseen test fold')
            upload = gr.Audio(type='filepath', label='...or upload / record your own sound')
        go = gr.Button('Classify', variant='primary')
        audio = gr.Audio(label='input'); spec = gr.Plot(label='mel spectrogram')
        with gr.Row():
            outs = [gr.Label(num_top_classes=5, label=n) for n in MODELS]
        go.click(demo, [pick, upload], [audio, spec, *outs])
    app.launch(debug=False)
