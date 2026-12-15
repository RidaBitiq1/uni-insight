# MODEL CARD — UNI-Insight (Credit Approval Classifier v1.0)

## 1. Përmbledhje dhe Qëllimi i Modelit (Model Details)
* **Emri i Modelit:** UNI-Insight Credit Risk MLP (`MLPClassifier`)
* **Versioni:** 1.0 (Dhjetor 2026)
* **Arkitektura:** Multi-Layer Perceptron (Rrjet Nervor me dy shtresa të fshehura: 64 dhe 32 neurone), i mbështetur nga algoritmet e kërkimit (BFS, UCS, A*) dhe moduli i auditimit të drejtësisë.
* **Qëllimi:** Mbështetje e vendimmarrjes për analistët e kredisë në vlerësimin fillestar të aplikimeve për kredi konsumatore (Varianti 14).
* **Përdorimi i synuar:** Shërben si mjet rekomandues (`MIRATOHET` / `REFUZOHET` / `SHQYRTIM NJERËZOR`) dhe nuk zëvendëson vendimin përfundimtar njerëzor.

## 2. Të Dhënat e Stërvitjes dhe Vlerësimit (Training & Evaluation Data)
* **Burimi:** Dataset sintetik i gjeneruar posaçërisht për projektin UNI-Insight (1,000 regjistrime, 0 të dhëna personale reale).
* **Ndarja (pa rrjedhje të të dhënave):** 60% Train (600 raste), 20% Validation (200 raste), 20% Test (200 raste) me `stratify=y` dhe `random_state=42`.
* **Variablat hyrës (5):** `mosha`, `te_ardhurat`, `shuma_kredise`, `kohezgjatja_muaj`, `historia_kreditore`.
* **Përpunimi:** Imputimi i vlerave të munguara me medianë dhe standardizimi (`StandardScaler`) të llogaritura ekskluzivisht mbi setin `Train`.

## 3. Performanca dhe Metrikat (Metrics)
Vlerësimi me 5-Fold Stratified Cross-Validation dhe krahasimi me modelet e tjera:
* **Baseline (Dummy Classifier):** F1-Score = `0.8495` | ROC-AUC = `0.5000`
* **Logistic Regression:** F1-Score = `0.9384` | ROC-AUC = `0.9714`
* **Random Forest (Tuned):** F1-Score = `0.9489` | ROC-AUC = `0.9722`
* **Neural Network (MLP - Modeli Kryesor):** **F1-Score = `0.9629`** | **ROC-AUC = `0.9865`**
* **Verifikimi i implementimit nga e para:** `MyKNN` arriti **100.00%** përputhje me `scikit-learn`; algoritmi `A*` arriti **100%** përputhje të kostos (`9.5`) me `networkx`.

## 4. Kontrolli i Paanshmërisë dhe Drejtësia (Fairness Audit — Varianti 14)
Modeli u auditua për paragjykim sipas moshës (`< 30 vjeç` kundrejt `>= 30 vjeç`):
* **Para masës zbutëse (Pragu 0.50):** Grupi `< 30 vjeç` kishte Recall `94.12%` (miratimi `76.60%`), ndërsa grupi `>= 30 vjeç` kishte Recall `92.92%` (miratimi `75.82%`).
* **Pas masës zbutëse (Pragu 0.42 për `< 30 vjeç`):** Recall për aplikantët e rinj u rrit në **`100.00%`** (miratimi `89.36%`), duke eliminuar refuzimet e padrejta për të rinjtë e kualifikuar.

## 5. Qëndrueshmëria (Red Team Stress Testing)
* **Data Drift:** Zbulohet automatikisht përmes testit Kolmogorov-Smirnov (`p-value = 2.41e-56`).
* **Zhurmë në etiketa (10%):** Rënie e kontrolluar e F1-Score nga `0.9211` në `0.8851`.
* **Vlera të munguara (20%):** Funksionon pa ndërprerje falë imputimit me medianë (`F1 = 0.9126`).
* **Validimi i hyrjeve:** Refuzon vlerat e pamundura (p.sh. `mosha < 18` ose `te_ardhurat <= 0`) dhe i dërgon për shqyrtim njerëzor.

## 6. Kufizimet dhe Përdorimi i Përgjegjshëm (Limitations & Ethics)
* **Kur NUK duhet përdorur:** Për kredi mbi 15,000 EUR, aplikantë me profil kufitar, apo raste kur monitorimi sinjalizon ndryshim të tregut (*Data Drift*).
* **Mbikëqyrja njerëzore:** Kërkohet rishikim i detyrueshëm nga zyrtari i kredisë për çdo rast të shënuar nga validatori.
