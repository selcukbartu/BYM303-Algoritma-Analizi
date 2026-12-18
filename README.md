# BYM303 – Yapay Zekâ Algoritmalarında Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi

Bu depo, **BYM303 Algoritma Analizi** dersi kapsamında beş klasik makine öğrenmesi algoritmasının (LogReg, KNN, SVM, DT, RF) **zaman, bellek, enerji tüketimi ve sınıflandırma performansı** boyutlarında deneysel olarak karşılaştırılması için geliştirilen betikleri ve ham deney sonuçlarını içerir.

## Deney Özeti

- **Veri Seti:** OpenML Adult (ID: 1590) — sınıf oranları korunarak seçilmiş 20.000 örneklik tabakalı alt küme, one-hot encoding sonrası 105 özellik.
- **Modeller:** Logistic Regression (L-BFGS), K-Nearest Neighbors ($k=5$), Support Vector Machine (RBF), Decision Tree (Gini), Random Forest (100 ağaç).
- **Protokol:** 5 rastgele tohum (`seed ∈ {0, 1, 2, 3, 4}`), %80 eğitim / %20 test bölmesi ve dört eğitim ölçeği (%10, %25, %50, %100; $n \in \{1600, 4000, 8000, 16000\}$, $m = 4000$).
- **Ortam:** Yalnızca CPU (detaylı donanım ve kütüphane sürümleri için `system_info.json`).
- **Ölçüm Araçları:** `time.perf_counter`, `psutil` (5 ms aralıklı RSS izleme), `pickle` (model boyutu) ve `CodeCarbon` (çevrimdışı enerji tahmini).

## Depo Yapısı

```text
├── deney.py                # 5 model × 4 ölçek × 5 tohum deney koşumu ve ölçüm betiği
├── analiz.py               # Özet tablolar, ampirik ölçeklenme (n^α) uyumu ve grafik üretimi
├── results.csv             # Tüm koşumların (100 kayıt) ham zaman, bellek, enerji ve başarı verileri
├── summary_full_frac.csv   # Tam eğitim verisi (n=16.000) için ortalama ± std özeti
├── empirical_scaling.csv   # Log-log regresyon ampirik ölçeklenme üsleri (α) ve R² değerleri
├── system_info.json        # Deneyin yürütüldüğü donanım ve yazılım ortamı bilgisi
└── figures/                # Makalede kullanılan ölçeklenme ve 4D ödünleşim grafikleri
```

## Kurulum ve Çalıştırma

Gerekli kütüphaneleri kurun:

```bash
pip install scikit-learn numpy pandas matplotlib codecarbon psutil
```

Deneyleri baştan yürütmek ve çıktıları üretmek için:

```bash
python deney.py
python analiz.py
```

> **Not:** `results.csv` zaten repoda yer aldığı için yalnızca grafik ve özet tabloları yeniden üretmek isterseniz doğrudan `python analiz.py` çalıştırabilirsiniz.

## Öne Çıkan Sonuçlar ($n = 16.000$, 5 Tekrar Ortalaması)

| Model | F1-Score | ROC-AUC | Eğitim Süresi (s) | Tahmin Süresi (s) | Eğitim Enerjisi (J) | Model Boyutu | Ampirik Üs ($\alpha_{\text{fit}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg** | 0,6561 | 0,9040 | 0,122 | 0,0016 | 11,07 | 1,48 KB | 0,475 |
| **DT** | 0,6138 | 0,7474 | 0,203 | 0,0024 | 8,31 | 510 KB | 1,065 |
| **KNN** | 0,5849 | 0,8369 | 0,005 | 0,2677 | 0,47 | 13,25 MB | 0,317 |
| **RF** | 0,6722 | 0,9037 | 3,127 | 0,1361 | 119,01 | 63,06 MB | 0,354 |
| **SVM** | 0,6320 | 0,8878 | 13,382 | 3,5462 | 509,92 | 5,34 MB | 2,061 |
