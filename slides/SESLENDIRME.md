# Seslendirme metni (videoyla birebir)

Videoyu oynat, her satırı yanındaki zamanda oku. Sakin oku; her bölümün sonunda 2 sn boşluk var.

**0:00 - Slayt 1 - Başlık**  
Hello, I am Rabia Demir. This is my Visual Programming final project: Listening Machines. I compare classical machine learning and deep learning for recognising everyday sounds.

**0:15 - Slayt 2 - Motivation**  
Machines that recognise sounds help smart cities, security systems and hearing-impaired people. It is hard, because many sounds are similar and labelled data is small. My task: given a five-second clip, find which of fifty classes it is.

**0:37 - Slayt 3 - Dataset**  
I use ESC-50: two thousand five-second clips, fifty classes, forty clips each, in five categories, with five official folds. Humans reach eighty-one percent.

**0:51 - Slayt 4 - Questions**  
I ask how far classical models go, how much a CNN gains, what pretraining adds, and what the models cost. I compare all four models under one fair protocol.

**1:08 - Slayt 5 - Pipeline**  
Each clip is resampled to sixteen kilohertz. I build three inputs and train four models with five-fold cross-validation, so every clip is tested by a model that never saw it.

**1:26 - Slayt 6 - Features**  
The classical models get two hundred ten hand-crafted features. The CNN gets a log-mel spectrogram, like an image of the sound.

**1:39 - Slayt 7 - Models**  
The models are a random forest, an SVM, a CNN trained from scratch, and the Audio Spectrogram Transformer, pretrained on AudioSet and fine-tuned on ESC-50.

**1:54 - Colab 1 - Notebook ve T4**  
This is the notebook in Google Colab. It runs on a T4 GPU, as you can see here.

**2:05 - Colab 2 - Veri**  
It downloads ESC-50 from GitHub and loads all two thousand clips, eighty per category in every fold.

**2:16 - Colab 3 - Klasik modeller**  
Here the random forest and the SVM are trained on each of the five folds.

**2:26 - Colab 4 - CNN**  
Then the CNN is trained on each fold, in about three minutes per fold.

**2:35 - Colab 5 - AST**  
And the transformer: it is already near ninety percent after only one epoch.

**2:44 - Colab 6 - Sonuç tablosu**  
Finally all metrics are computed and every figure is saved. A second run gave the same results within a fraction of a point.

**2:58 - Slayt 8 - Results**  
Random forest fifty-seven point eight percent, SVM fifty-four point one, CNN eighty-four point two, and AST ninety-four point seven. Both deep models beat humans.

**3:12 - Slayt 9 - Metrics**  
Precision, recall and F1 are close to accuracy, and the results are stable across folds.

**3:22 - Slayt 10 - Confusion**  
The AST puts ninety-seven percent of clips in the right category; the classical models only about seventy.

**3:33 - Slayt 11 - Hard classes**  
Classical models fail on short clicks like a mouse click. For all models, machine and wind noises are the hardest.

**3:46 - Slayt 12 - ROC**  
The ROC curves show the same ranking; the AST reaches an AUC of almost one.

**3:55 - Slayt 13 - Training**  
The CNN learns slowly over sixty epochs. The AST is strong from the first epoch, thanks to pretraining.

**4:07 - Slayt 14 - Grad-CAM**  
Grad-CAM shows the CNN listens to the barks themselves and ignores the silence.

**4:16 - Slayt 15 - t-SNE**  
In this t-SNE plot, the AST forms clear, separate groups for the classes.

**4:24 - Slayt 16 - Efficiency**  
The CNN is the best trade-off: seventy times smaller and forty times faster than the AST.

**4:35 - Slayt 17 - Comparison**  
Compared with published work, my models are above the original baselines and close to the reported state of the art.

**4:47 - Slayt 18 - Conclusion**  
To conclude: the pretrained transformer is the most accurate, the CNN is the best balance. Limitations are short clean clips and a single run per fold.

**5:03 - Demo**  
The notebook ends with an interactive demo: you pick an unseen clip or upload your own sound, and all four models answer side by side.

**5:18 - Kapanış**  
Thank you for listening.

_Toplam süre: 5:22_
