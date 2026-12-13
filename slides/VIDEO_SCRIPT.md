# Video sunum senaryosu (yaklaşık 15 dakika)

> **GÜNCEL DEĞİL:** Kısa seslendirme metni `SESLENDIRME.md` dosyasında; o, `video/SUNUM_sessiz.mp4` ile birebir eşleşiyor.
> Bu dosya yalnızca uzun, canlı kayıt seçeneği için duruyor.

> **SAY** satırları videoda İngilizce söyleyeceğin metin. **ACTION** satırları ekranda yapacağın şeyler.
> Ezberlemen gerekmiyor: sakin, kendi hızında oku. Dakikada ~130 kelimeyle toplam ~15 dakika tutar.
> Cümleleri kendi ağzına göre değiştirmekten çekinme; doğal konuşmak okumaktan iyidir.

## Kayıttan önce

> **ACTION — kayıttan ~1 saat önce:** Colab'da notebook'u aç (`notebooks/esc50_sound_classification.ipynb`,
> GitHub'daki en son hali). **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU**, sonra
> **Çalışma zamanı → Tümünü çalıştır**. ~45-60 dakika sürer. Bitince inen `esc50_outputs.zip`'i proje klasörüne
> koy (yeni t-SNE figürü için lazım). Sekmeyi kapatma: en alttaki demo açık kalsın.

> **ACTION — hazırlık:** `slides/slides.pdf`'i tam ekran aç. Telefonunla 5 saniyelik bir ses kaydet
> (ör. kapıya vurma, köpek, alkış, su akıtma) ve bilgisayara at; demoda yükleyeceksin.

> **ACTION — kayıt:** Tüm ekranı mikrofonla kaydet (Windows: **Win + Alt + R** Xbox Game Bar, ya da OBS).
> Bildirimleri kapat.

**Zaman planı**

| Bölüm | Ne | Süre |
|---|---|---|
| 1 | Slaytlar 1-7: problem, veri, yöntem, modeller | ~5 dk |
| 2 | Google Colab: kod ve çalışmış çıktılar | ~3,5 dk |
| 3 | Slaytlar 8-18: sonuçlar, karşılaştırma, sonuç | ~5 dk |
| 4 | Canlı demo (slayt 19 + Colab) | ~1,5 dk |

---

## BÖLÜM 1 — Slaytlar (yaklaşık 5 dakika)

### Slayt 1 — Başlık
**SAY:** Hello, my name is Rabia Demir. This is my final project for the Visual Programming course,
taught by Mohanad Alayedi. The title is "Listening Machines": I compare classical machine learning and
deep learning models for recognising everyday sounds.

### Slayt 2 — Why teach machines to listen?
**SAY:** People recognise a dog barking, rain or a siren almost instantly. Machines that can do the same
are useful for noise monitoring in smart cities, for security systems, smart homes, alerts for
hearing-impaired people and wildlife monitoring. The task is hard: environmental sounds have no grammar
like speech and no rhythm like music, some classes sound very similar, for example crackling fire and
frying food, and there is very little labelled data. My task is simple to state: given a five-second
clip, decide which of fifty classes it belongs to. And my question is: how far do classical models go,
and what do deep learning models add, when everything else is kept the same?

### Slayt 3 — The dataset: ESC-50
**SAY:** I use ESC-50, a public benchmark by Karol Piczak. It has two thousand clips of five seconds,
fifty classes with exactly forty clips each, grouped into five categories: animals, natural sounds,
human sounds, interior and exterior sounds. On the right you see one example per category: on the left
the waveform, on the right the spectrogram. You can see the dog's barks as separate events, rain as
noise everywhere, the baby's cry and the siren as curved harmonic lines. The dataset comes with five
official folds, and humans recognise these sounds with eighty-one percent accuracy.

### Slayt 4 — Research questions and contributions
**SAY:** I ask four questions. One: how far do hand-crafted features with classical classifiers go?
Two: how much does a CNN trained from scratch gain? Three: what does large-scale pretraining add?
And four: beyond accuracy, what goes wrong, what do the models listen to, and what do they cost? My
contributions are one fair benchmark of four models under the same protocol, a full evaluation with
many metrics, explainability and cost analysis, and one reproducible Colab notebook with a live demo.

### Slayt 5 — Pipeline
**SAY:** This is the pipeline. Every clip is resampled to sixteen kilohertz and cut to five seconds.
From it I build three representations: a vector of hand-crafted features, a log-mel spectrogram, and the
filterbank the transformer expects. These feed four models. Each model is trained five times with the
official folds, always testing on a fold it has never seen, so every clip gets exactly one honest
prediction. Then I evaluate everything and finish with an interactive demo.

### Slayt 6 — Three ways to describe a sound
**SAY:** For the classical models, I compute 210 numbers per clip: MFCCs and their changes over time,
spectral shape, energy and pitch-related features, each summarised by mean and standard deviation. For
the CNN, the sound becomes an image: a log-mel spectrogram of 128 bands by 251 time frames. The graph
shows that the five categories already differ on average, but classes inside one category are much
closer; that is where the real difficulty is.

### Slayt 7 — Four models
**SAY:** The four models. Two classical: a random forest with five hundred trees, and a support vector
machine with an RBF kernel. Two deep learning models: a CNN with four convolutional blocks that I train
from scratch, with data augmentation called SpecAugment and mixup; and the Audio Spectrogram Transformer,
AST, which was pretrained on two million YouTube clips; I replace its output layer and fine-tune it on
ESC-50.

---

## BÖLÜM 2 — Google Colab (yaklaşık 3,5 dakika)

> **ACTION:** Colab sekmesine geç. Önce sağ üstte bağlı çalışma zamanını göster (**T4**).

**SAY:** Now let me show the notebook in Google Colab. It runs on a T4 GPU. I ran all cells before
recording, because the full run takes about fifty minutes, so you see the real outputs of that run.

> **ACTION:** En üste kaydır, başlık ve model tablosunu göster. Sonra "1. Setup" hücresinin çıktısını göster
> (`device=cuda`, `Tesla T4`).

**SAY:** The first cells install the libraries and check the GPU. Here it says device cuda, Tesla T4.

> **ACTION:** "2. Download and load ESC-50" hücresine in; çıktıdaki "2000 clips loaded" satırını ve fold/kategori
> tablosunu göster.

**SAY:** The notebook downloads ESC-50 directly from GitHub and loads all two thousand clips. The
table confirms the five folds with eighty clips of every category each.

> **ACTION:** "4. Exploring the data" figürünü kısaca göster.

**SAY:** These are the example spectrograms from the slides; every figure in my report is created here.

> **ACTION:** "5. Classical machine learning" hücresine in; fold doğruluklarını göster.

**SAY:** Here the random forest and the SVM are trained, five times each. You can see the accuracy of
every fold, between fifty-one and sixty percent.

> **ACTION:** "6. CNN" hücresine in; `class SoundCNN` kodunu birkaç saniye göster, sonra çıktıdaki fold doğruluklarını.

**SAY:** This is the CNN: four convolutional blocks, then pooling over frequency and time. Training uses
random masks and mixup. Each fold takes about three minutes, and the accuracy is around eighty-four
percent.

> **ACTION:** "7. AST" hücresine in; epoch satırlarını göster.

**SAY:** And this is the transformer. It downloads the pretrained checkpoint and fine-tunes it for four
epochs per fold. You can see it is already near ninety percent after the first epoch, because of
pretraining.

> **ACTION:** "8. Results" tablosunu göster.

**SAY:** Finally the notebook computes all metrics on the out-of-fold predictions and saves the figures.
Let me go back to the slides to discuss them.

---

## BÖLÜM 3 — Sonuçlar (yaklaşık 5 dakika)

> **ACTION:** Slaytlara dön, slayt 8.

### Slayt 8 — Results at a glance
**SAY:** Here are the results. The random forest reaches fifty-seven point eight percent, the SVM
fifty-four point one, the CNN eighty-four point two and the AST ninety-four point five percent. The dashed
line is human accuracy, eighty-one point three: both deep models are above it. And this ranking is the
same in every single fold.

### Slayt 9 — Accuracy, precision, recall, F1
**SAY:** Because the dataset is balanced, precision, recall and F1 are very close to accuracy for every
model. The results are stable: the standard deviation over folds is only one and a half to three points,
and even the worst fold of the AST is better than the best fold of the CNN.

### Slayt 10 — Confusion matrices
**SAY:** The confusion matrices at category level show how the models fail. The classical models put
only about seventy percent of the clips in the right category, and their errors are spread everywhere.
The AST gets ninety-seven percent right, and almost half of its few errors stay inside the correct
category, so its mistakes are between similar sounds.

### Slayt 11 — Which sounds are hard?
**SAY:** Which sounds are hard? The classical models almost completely fail on short clicks, like a mouse
click or water drops: an average over five seconds cannot describe a few short clicks in silence. The
CNN, which sees the pattern in time, solves most of them. The hardest sounds for all models are machine
and weather noises: helicopter, washing machine, wind and engine. And the AST's mistakes are
understandable: an airplane taken for wind, a helicopter for an airplane.

### Slayt 12 — ROC curves
**SAY:** The ROC curves show the same ranking. The classical models have an AUC of about zero point
nine six: even when they are wrong, the right class is usually among their top five. In the zoomed view,
at one percent false positives, the AST already finds ninety-nine percent of the right classes.

### Slayt 13 — How the deep models learn
**SAY:** These are the training curves. The CNN starts from chance and slowly climbs to about eighty-four
percent over sixty epochs. The AST is already at eighty-eight to ninety-four percent after the first
epoch: most of its knowledge comes from pretraining.

### Slayt 14 — Grad-CAM
**SAY:** What does the CNN listen to? Grad-CAM colours the parts of the spectrogram that drove the
decision. For the dog, it looks at the individual barks and ignores the silence between them. For the
siren, which it wrongly called a cow, it only used the rising beginning of the tone, which may sound
like the start of a moo.

### Slayt 15 — t-SNE
**SAY:** This plot shows the learned representations of one test fold in two dimensions. The AST
forms tight, separate groups for the classes, and similar categories end up close to each other,
although the model was never told about the categories.

### Slayt 16 — Efficiency
**SAY:** Is the best model also practical? The CNN is the best trade-off: it is about seventy times
smaller and forty times faster than the AST, for ten points less accuracy; it could run on a phone. The
AST needs three hundred forty-five megabytes. A surprise: the random forest is two hundred thirty-nine
megabytes, because it stores five hundred full trees.

### Slayt 17 — Comparison with existing works
**SAY:** Compared with published work on the same folds: my classical models improve the original
baselines by about fourteen points, with the same kind of classifier, so the gain comes from better
features. My CNN improves Piczak's CNN by twenty points and is close to EnvNet-v2. My AST is about one
point below the value in its paper, with only four epochs of fine-tuning.

### Slayt 18 — Conclusion and limitations
**SAY:** To conclude: classical models reach fifty-four to fifty-eight percent and fail on short clicks; a
CNN trained from scratch reaches eighty-four percent and beats human listeners; the pretrained transformer
reaches ninety-four and a half percent. The CNN is the best balance of accuracy, speed and size. The
limitations: the clips are short and clean, some were pre-processed differently per class, the
transformer has already seen similar sounds during pretraining, and I ran each fold only once. Next steps
would be testing with noise and real recordings, and compressing the transformer into a small model.

---

## BÖLÜM 4 — Canlı demo (yaklaşık 1,5 dakika)

### Slayt 19 — Live demo
**SAY:** Finally, a live demo.

> **ACTION:** Colab'a geç, en alta in (17. bölüm, "What is this sound?"). Listeden bir klip seç
> (ör. `dog` ya da `siren`), **Classify**'a bas.

**SAY:** I choose a clip from the test fold that these models never saw during training. Here is the
sound and its spectrogram, and the four models answer side by side, with their top five classes and
confidence.

> **ACTION:** Klibi çal; dört sonucu göster. Sonra telefonla kaydettiğin sesi **upload** alanına yükle, **Classify**.

**SAY:** And now a sound I recorded myself with my phone. ... As you can see, the deep models are much
more confident and usually right, while the classical models spread their probability over several
classes.

> **ACTION:** Slaytlara dön, son slayt.

**SAY:** Thank you for listening.

---

## Kayıttan sonra
- Videoyu kontrol et: ses net mi, ekrandaki yazılar okunuyor mu?
- İkinci Colab çalıştırmasından inen `esc50_outputs.zip`'i proje klasörüne koy ve bana haber ver: yeni
  t-SNE figürünü rapora ve slayta koyacağım.
