<h1>NLP News Analysis System</h1>
<h2>Scurt rezumat</h2>
Acest proiect implementează un sistem complet de analiză automată a articolelor de știri folosind tehnici de Natural Language Processing (NLP).

Sistemul procesează articole din dataset-ul News classification dataset for NLP și realizează:

- clasificare multi-clasă (13 categorii)
- sumarizare automată a articolelor

<h2>Plan</h2>

Planul acestui proiect este:

Definirea și implementarea unui pipeline complet de procesare text, care include etape de reprezentare, curățare și normalizare a datelor. Scopul este de a obține date consistente pentru modelele ulterioare, evitând pierderea de informație relevantă.

Explorarea și compararea mai multor abordări de clasificare multi-clasă. La final, va fi ales modelul cu cea mai buna performanță

Implementarea unui modul de sumarizare automată, bazat pe un model LLM de dimensiune redusă, capabil să genereze sumare scurte (2–3 propoziții). Testarea se va face cu mai multe prompt-uri.

Analiza critică a rezultatelor obținute, atât pentru clasificare cât și pentru sumarizare, prin investigarea erorilor, identificarea tiparelor de eșec și evaluarea limitărilor modelelor utilizate în raport cu datele și constrângerile proiectului.

Setup

Proiectul a fost dezvoltat folosind:

Python 3.10+

```
numpy
pandas
pyarrow
beautifulsoup
nltk
scikit-learn
matplotlib
transformers
torch
PyYAML
ipykernel
python-box==6.0.2
ensure==1.0.2
```

Se recomandă utilizarea unui mediu virtual pentru izolarea dependențelor.

Creare environment:

```
conda create -p env python==3.10 -y
```

Pentru activarea environmetului se va folosi:

```
conda activate <path-to-env>
```

or

```
conda activate ..\Project\classif-summar-env
```

Instalare dependințe:

```
pip install -r requirements.txt
```

A se rula inițial o dată fișierele main.py și runner pentru a avea modelele necesare:

```
python main.py
python runner.py
```

<h2>Configurare și logging</h2>

<h3>Gestionarea configurațiilor (YAML)</h3>

Configurarea pipeline-ului este realizată prin intermediul unor fișiere YAML, care sunt încărcate folosind o funcție dedicată.

Fișierul config.yaml conține setări ce permit antrenarea și testarea dataset-ului cu diferite modele și parametrii.
Acest conține și un scurt set de instrucțiuni.

Citirea fișierelor de configurare este realizată prin funcția read_yaml().

Conținutul YAML este convertit într-un obiect de tip ConfigBox, care permite accesarea valorilor prin notație de tip atribut.

<h3>Sistem de logging</h3>

Pentru monitorizarea execuției pipeline-ului, a fost implementat un sistem de logging bazat pe biblioteca standard logging.

Log-urile sunt salvate în directorul logs/, într-un fișier dedicat.

Mesajele sunt afișate atât în consolă, cât și în fișier
fiecare mesaj include:

- timestamp
- nivelul de severitate
- modulul din care provine
- mesajul propriu-zis

<h2>Dataset</h2>

Proiectul utilizează dataset-ul **News classification dataset for NLP**, disponibil pe Kaggle:

https://www.kaggle.com/datasets/alessandrolobello/guardian/data

<h3>Structura datelor</h3>

Dataset-ul conține 41919 înregistrări. Acestea sunt articole de știri din diferite domenii, fiecare fiind caracterizat prin:

- article – conținutul complet al articolului
- url – link-ul către articolul original
- label – eticheta clasei (13 categorii)

Distribuția articolelor pe categorii evidențiază următoarea repartiție:

```
sport	6150
film	6036
music	5295
culture	4005
food	3912
world	3111
business	2579
environment	2309
money	2153
fashion	2007
technology	1696
science	1375
games	1211
```

Se observă că distribuția claselor este dezechilibrată.
Dataset-ul conține și un număr mare de caractere speciale (ex. simboluri Unicode, emoji-uri) si tag-uri HTML, ce pot fi considerate ca zgomot. Printre acestea se numără: 'ヤ','【','🙊','🆎','þ','ӓ': 1,'𝑬','\xa0'. În plus, acesta conține articole duplicate.

Mai jos putem observa distribuția categoriilor

![here](media\Barplot.png)

<h3>Preprocesarea</h3>
Înainte de antrenarea modelelor, dataset-ul a fost supus unei etape de curățare și normalizare, cu scopul de a reduce zgomotul din date și de a obține reprezentări textuale mai consistente.

- eliminarea articolelor duplicate
- eliminarea marcajelor HTML
- eliminarea conținutului boilerplate specific interfeței site-ului
- eliminarea timestamp-urilor și a informațiilor auxiliare
- normalizarea caracterelor speciale, a ghilimelelor și a cratimelor
- transformarea unor simboluri precum £, $, €, % în tokeni textuali
- păstrarea rating-urilor cu stele sub forma de rating(ex:★-> rating_1)
- eliminarea emoji-urilor și a simbolurilor decorative
- conversia textului la lowercase
- tokenizarea textului
- eliminarea stopword-urilor din limba engleză
- eliminarea textelor cu mai puțin de 20 de tokeni
- aplicarea tehnicilor de stemming pentru reducerea cuvintelor la forma lor rădăcină (ex: running → run), cu scopul de a diminua variațiile morfologice
- aplicarea lematizării pentru transformarea cuvintelor la forma lor de bază corectă din punct de vedere lingvistic (ex: better → good), menținând mai bine sensul semantic

Pentru preprocesarea textului ce urmează să fie sintetizat s-a folosit o serie mai scurtă de preproceesări. Acestea sunt:

- eliminarea articolelor duplicate
- eliminarea marcajelor HTML
- eliminarea conținutului boilerplate specific interfeței site-ului
- eliminarea timestamp-urilor și a informațiilor auxiliare
- normalizarea caracterelor speciale, a ghilimelelor și a cratimelor
- transformarea unor simboluri precum £, $, €, % în tokeni textuali

Aplicare tehnicii de undersampling pentru echilibrarea dataset-ului, prin reducerea numărului de exemple din fiecare clasă la nivelul clasei minoritare, fără generarea de date artificiale.

Se obțin două variante ale setului de date:

- un set inițial, dezechilibrat
- un set echilibrat

Dataset-ul este utilizat în două task-uri principale:

Clasificare multi-clasă:

- input: text articol
- output: categorie (una din cele 13 categorii)

Sumarizare

- input: articol complet
- output: sumar scurt (2–3 propoziții)

<h3>Limitări</h3>

- lipsa unui set dedicat pentru sumarizare (nu există ground truth)
- anumite categorii pot fi similare
- articolele scurte pot afecta performanța modelelor simple, având mult zgomot

Posibile îmbunătățiri:

- analiza mai multor articole pentru a observa ce alte elemente din interfața intervalului apar în texte, pentru a le putea elimina

<h2>Antrenarea modelului</h2>

Etapa de antrenare începe după încărcarea dataset-ului preprocesat și împărțirea acestuia în două subseturi: train și test. Distribuția claselor se realizează prin stratificare. Datele au fost împărțite astfel:

- 80% set-ul de antrenare
- 20% set-ul de testare

Aceste valori se pot schimba din config.yaml

În continuare, etichetele claselor sunt transformate în format numeric cu ajutorul unui LabelEncoder.

Modelul de clasificare este construit sub forma unui Pipeline, care include:

- vectorizarea textului bazată pe TF-IDF
- clasificarea cu class_weight="balanced"

```
       pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", <model_used>(class_weight="balanced"))
    ])
```

Alegerea unei structuri de tip pipeline permite aplicarea unitară a etapelor de transformare și clasificare, reducând riscul de inconsistență între antrenare și inferență.

Pentru optimizarea hiperparametrilor, este utilizat GridSearchCV, cu cross-validation pe 5 fold-uri și metrica principală F1 macro. Această metrică a fost aleasă deoarece oferă o evaluare mai echilibrată în probleme multi-clasă, mai ales în prezența dezechilibrului între categorii.

Modelul, împreună cu encoder-ul etichetelor și versiunea de scikit-learn, sunt salvate în directorul models/ în format .joblib.

<h2>Testarea modelului</h2>

Pentru testare, este încărcat modelul salvat, împreună cu encoder-ul asociat. Predicțiile sunt generate pe setul X_test, iar rezultatele sunt comparate cu etichetele reale din y_test.

```
grid = GridSearchCV(
    estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring=metric,
        n_jobs=1,
        verbose=2
    )
```

Evaluarea finală se realizează folosind aceste metrici:

- Accuracy
- F1 macro
- F1 weighted
- Classification report

<h2>Modele folosite și rezultate</h2>

Modelele folosite cu cele mai bune rezultate sunt:

- Support Vector Classifier
- Logistic Regression

<h3>Support Vector Classifier</h3>

Am ales să testez inițial cu acest model datorită faptului că funcționează bine cu Tfidf. Tfidf produce vectori sparse de dimensiune mare, în care fiecare feature corespunde unui termen din vocabular. SVM este potrivit pentru acest tip de date deoarece poate gestiona eficient spații de dimensiune mare și găsește frontiere de decizie optime.

Antrenarea s-a realizat pe trei texte cu preprocesări diferite:

- preprocesări generale
- preprocesări generale + stemming
- preprocesări general + lemmatization

Grid Search-ul folosit pentru a acest model a fost:

```
param_grid = [
    {
        "tfidf__ngram_range": [(1,2),(1, 3)],
        "tfidf__max_features": [10000,20000],
        "tfidf__min_df": [3,5],
        "tfidf__max_df": [0.8,0.9],
        "tfidf__sublinear_tf": [True,False],

        "clf__kernel": ["linear"],
        "clf__C": [0.1, 1, 10]
    },
    {
        "tfidf__ngram_range": [(1,2),(1, 3)],
        "tfidf__max_features": [10000,20000],
        "tfidf__min_df": [3,5],
        "tfidf__max_df": [0.8,0.9],
        "tfidf__sublinear_tf": [True,False],

        "clf__kernel": ["rbf"],
        "clf__C": [0.1, 1, 10],
        "clf__gamma": ["scale", 0.01, 0.001]
    },
    {
        "tfidf__ngram_range": [(1,2),(1, 3)],
        "tfidf__max_features": [10000,20000],
        "tfidf__min_df": [3,5],
        "tfidf__max_df": [0.8,0.9],
        "tfidf__sublinear_tf": [True,False],

        "clf__kernel": ["poly"],
        "clf__C": [0.1, 1, 10],
        "clf__degree": [2, 3],
        "clf__gamma": ["scale"]}
]

```

<h4>Setul cu preprocesări generale</h4>

Cei mai buni parametri au fost:

```
'clf__C': 1, 'clf__kernel': 'linear', 'tfidf__max_df': 0.9, 'tfidf__max_features': 10000, 'tfidf__min_df': 5, 'tfidf__ngram_range': (1, 3), 'tfidf__sublinear_tf': True
```

Cu acestea s-a obținut un scor F1 Macro de 0.8886.

Pe setul de testare s-au obținut urmatoarele rezultate.

```
=== REZULTATE PE TEST ===
Accuracy       : 0.9036
F1 macro       : 0.8916
F1 weighted    : 0.9031

Classification report:
              precision    recall  f1-score   support

           0       0.83      0.82      0.83       516
           1       0.80      0.74      0.77       801
           2       0.81      0.90      0.86       462
           3       0.94      0.93      0.94       401
           4       0.91      0.93      0.92      1207
           5       0.96      0.97      0.96       783
           6       0.96      0.97      0.96       242
           7       0.88      0.87      0.87       431
           8       0.91      0.93      0.92      1059
           9       0.81      0.80      0.81       275
          10       0.99      0.99      0.99      1230
          11       0.88      0.85      0.86       339
          12       0.92      0.88      0.90       622

    accuracy                           0.90      8368
   macro avg       0.89      0.89      0.89      8368
weighted avg       0.90      0.90      0.90      8368
```

Matricea de confuzie este următoarea

![here](media\SVC.png)

<h4>Setul cu preprocesări generale + stemming</h4>

Cei mai buni parametri au fost:

```
'clf__C': 1, 'clf__kernel': 'linear', 'tfidf__max_df': 0.9, 'tfidf__max_features': 10000, 'tfidf__min_df': 5, 'tfidf__ngram_range': (1, 3), 'tfidf__sublinear_tf': True
```

Cu acestea s-a obținut un scor F1 Macro de 0.8899.

Pe setul de testare s-au obținut urmatoarele rezultate.

```
=== REZULTATE PE TEST ===
Accuracy       : 0.9042
F1 macro       : 0.8933
F1 weighted    : 0.9036

Classification report (test):
              precision    recall  f1-score   support

           0       0.84      0.82      0.83       516
           1       0.80      0.74      0.77       801
           2       0.83      0.92      0.87       462
           3       0.94      0.94      0.94       401
           4       0.91      0.94      0.92      1207
           5       0.96      0.97      0.96       783
           6       0.95      0.96      0.96       242
           7       0.87      0.86      0.87       431
           8       0.90      0.93      0.91      1059
           9       0.82      0.82      0.82       275
          10       0.99      0.99      0.99      1230
          11       0.89      0.85      0.87       339
          12       0.92      0.88      0.90       622

    accuracy                           0.90      8368
   macro avg       0.89      0.89      0.89      8368
weighted avg       0.90      0.90      0.90      8368
```

Matricea de confuzie este următoarea

![here](media\SVC_Stem.png)

<h4>Setul cu preprocesări generale + lemmatization</h4>

Cei mai buni parametri au fost:

```
'clf__C': 1, 'clf__kernel': 'linear', 'tfidf__max_df': 0.9, 'tfidf__max_features': 10000, 'tfidf__min_df': 5, 'tfidf__ngram_range': (1, 3), 'tfidf__sublinear_tf': True
```

Cu acestea s-a obținut un scor F1 Macro de 0.8885.

Pe setul de testare s-au obținut urmatoarele rezultate.

```
=== REZULTATE PE TEST ===
Accuracy       : 0.9046
F1 macro       : 0.8931
F1 weighted    : 0.9040

          precision    recall  f1-score   support

           0       0.83      0.81      0.82       516
           1       0.81      0.75      0.78       801
           2       0.83      0.91      0.87       462
           3       0.94      0.94      0.94       401
           4       0.91      0.94      0.92      1207
           5       0.96      0.97      0.96       783
           6       0.96      0.97      0.96       242
           7       0.87      0.87      0.87       431
           8       0.91      0.94      0.92      1059
           9       0.82      0.81      0.82       275
          10       0.99      0.99      0.99      1230
          11       0.88      0.85      0.86       339
          12       0.92      0.88      0.90       622

    accuracy                           0.90      8368
   macro avg       0.89      0.89      0.89      8368
weighted avg       0.90      0.90      0.90      8368
```

Matricea de confuzie este următoarea

![here](media\SVC_Lem.png)

<h3>Logistic Regression</h3>

Un alt model care a oferit rezultate foarte bune este Logistic Regression, acesta având performanțe apropiate de SVM. Totuși, SVM a obținut scoruri ușor mai ridicate, în special în ceea ce privește toate metricile.

Pentru Logistic Regression a fost inclusă doar varianta cu preprocesări generale. Au fost testate și variante care includeau stemming și lemmatization, însă performanța a fost ușor mai slabă.

Grid Search-ul folosit pentru a acest model a fost:

```
param_grid = [
    {
        "tfidf__ngram_range": [(1, 3)],
        "tfidf__max_features": [10000],
        "tfidf__min_df": [5],
        "tfidf__max_df": [0.9],
        "tfidf__sublinear_tf": [True],

        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs", "saga"],
        "clf__C": [0.1, 1, 10],
    },
    {
        "tfidf__ngram_range": [(1, 3)],
        "tfidf__max_features": [10000],
        "tfidf__min_df": [5],
        "tfidf__max_df": [0.9],
        "tfidf__sublinear_tf": [True],

        "clf__penalty": ["l1"],
        "clf__solver": ["saga"],
        "clf__C": [0.1, 1, 10],
    }
]
```

<h4>Setul cu preprocesări generale</h4>

Cei mai buni parametri au fost:

```
'clf__C': 1, 'clf__kernel': 'linear', 'tfidf__max_df': 0.9, 'tfidf__max_features': 10000, 'tfidf__min_df': 5, 'tfidf__ngram_range': (1, 3), 'tfidf__sublinear_tf': True
```

Cu acestea s-a obținut un scor F1 Macro de 0.8848.

Pe setul de testare s-au obținut urmatoarele rezultate.

```
=== REZULTATE PE TEST ===
Accuracy       : 0.9005
F1 macro       : 0.8888
F1 weighted    : 0.9000

Classification report (test):
              precision    recall  f1-score   support

           0       0.83      0.82      0.82       516
           1       0.79      0.75      0.77       801
           2       0.83      0.89      0.86       462
           3       0.94      0.92      0.93       401
           4       0.90      0.94      0.92      1207
           5       0.96      0.97      0.97       783
           6       0.96      0.96      0.96       242
           7       0.87      0.85      0.86       431
           8       0.91      0.92      0.91      1059
           9       0.81      0.81      0.81       275
          10       0.99      0.99      0.99      1230
          11       0.88      0.84      0.86       339
          12       0.90      0.88      0.89       622

    accuracy                           0.90      8368
   macro avg       0.89      0.89      0.89      8368
weighted avg       0.90      0.90      0.90      8368
```

Matricea de confuzie este următoarea

![here](media\LR.png)

<h3>Alte modele</h3>

Prin alte modele utilizate avem :

- Naive Bayes(F1 Macro=0.8341)
- Random Forest(F1 Macro=0.8333)
- k-Nearest Neighbors(F1 Macro=0.8313)

Pentru modelele KNN și Random Forest, s-au utilizat reprezentări bazate pe embeddings GloVe, deoarece acestea produc vectori denși de dimensiune fixă, mai potriviți decât TF-IDF pentru aceste tipuri de algoritmi.
În acest scop, a fost implementat un transformator custom (GloveEmbeddingTransformer) integrat într-un pipeline scikit-learn, care realizează conversia textului în vectori GloVe. Procesul presupune următorii pași:

- construirea unui vocabular folosind un tokenizer antrenat doar pe datele de training
- maparea fiecărui cuvânt din vocabular la vectorul său GloVe corespunzător
- pentru fiecare text, calcularea unei reprezentări finale prin media vectorilor cuvintelor valide
- ignorarea cuvintelor care nu există în embeddings (vectori zero)
  Astfel, fiecare articol este reprezentat printr-un vector dens de dimensiune fixă, care captează informație semantică la nivel de cuvinte.
  Această reprezentare este apoi utilizată ca input pentru modelele KNN și Random Forest, permițând acestora să funcționeze mai eficient comparativ cu utilizarea directă a vectorilor TF-IDF, care sunt de dimensiune mare și sparse.

A fost creat și un dataset echilibrat prin aplicarea tehnicii de undersampling, în care toate clasele au fost reduse la dimensiunea clasei minoritare (1211 exemple).Această abordare a fost posibilă deoarece dataset-ul inițial conține un număr suficient de mare de date. Scopul a fost evaluarea performanței modelului într-un scenariu în care toate clasele sunt reprezentate uniform, eliminând bias-ul către clasele dominant. Totuși, rezultatele au fost mai slabe ca antrenarea pe întreg set-ul de date, obținându-se maxim un F1 Macro de 0.8835.

<h3>Limitări</h3>

<h4>Cost computațional pentru GridSearch</h4>
Căutarea hiperparametrilor pe mai multe combinații și fold-uri implică un timp de antrenare ridicat.
<h4>Lipsa optimizării pentru inferență</h4>
Modelele nu sunt optimizate pentru rulare în timp real sau pentru procesarea unui volum mare de date.
<h4>Modele liniare (SVM, Logistic Regression)</h4>
Deși performante, aceste modele nu pot captura relații complexe între cuvinte sau context semantic profund.
<h4>Agregarea simplă a embeddings-urilor GloVe</h4>
Pentru KNN și Random Forest, reprezentarea textului s-a realizat prin media embedding-urilor, ceea ce duce la pierderea ordinii cuvintelor și a contextului.

<h3>Posibile îmbunătățiri</h3>
<h4>Utilizarea modelelor bazate pe embeddings contextuale</h4>
Modele precum BERT ar putea captura mai bine contextul și semnificația textului, îmbunătățind performanța.

<h4>Evaluare mai detaliată a erorilor</h4>
Analiza cazurilor în care modelul greșește poate duce la îmbunătățiri specifice (ex: confuzii între clase similare).

<h2>Pipeline de preprocesare și antrenare(main.py)</h2>

Se rulează întregul pipeline de machine learning, incluzând preprocesarea datelor și antrenarea modelului, pe baza unui fișier de configurare. Configurațiile sunt încărcate din config.yaml, după care se aplică pașii de preprocesare și se antrenează și evaluează modelul.

<h2>Pipeline de clasificare a unui singur text și scrierea unui rezumat(example_run.py)</h2>

Acest script rulează pipeline-ul final de inferență, combinând clasificarea și sumarizarea pentru un singur text. Textul poate fi preluat fie direct din cod, fie din setul de date, precizând linia articolului pe care dorim să-l preluăm. Dacă textul nu este luat din setul de date. Acesta este preprocesat. După este trimis către modulele classif și summary. Rezultatele sunt afișate în consolă, oferind atât categoria prezisă, cât și rezumatul textului.

<h2>Clasificarea unui singur text</h2>

Se realizează clasificarea unui text folosind modelul antrenat anterior. În pipeline, se aplică automat transformarea Tfidf și prezice categoria articolului. Modelul este citit din config.yaml, iar rezultatul final este afișat în consolă sub forma clasei prezise.

<h2>Rezumarea unui text</h2>

Acest modul generează un rezumat al unui text folosind modelul 'facebook/bart-large-cnn'. Textul este introdus într-un prompt cu instrucțiuni clare, tokenizat, apoi procesat de model.

Parametrii din model.generate() controlează modul în care este produs rezumatul. max_new_tokens și min_new_tokens stabilesc lungimea, num_beams=4 folosește beam search pentru a îmbunătăți calitatea, length_penalty=0.8 favorizează texte mai scurte, iar no_repeat_ngram_size=3 previne repetițiile. early_stopping=True oprește generarea când cele mai bune variante sunt complete, optimizând timpul de execuție.

'''

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        min_new_tokens=40,
        num_beams=4,
        length_penalty=0.8,
        no_repeat_ngram_size=3,
        early_stopping=True
    )

'''

Rezultatul este decodat în limbaj natural și afișat direct în consolă, oferind o versiune scurtă a conținutului inițial.

<h2>Varianta 1</h2>

În prima varianta, s-a folosit un model preantrenat pe rezumarea articolelor de știri. Acesta este **Sachin21112004/distilbart-news-summarizer**, oferind rezultate foarte bine pe articole.

Text inițial:

This was a rematch: Andy Murray had played Roger Federer in the Wimbledon final a month earlier, and lost. He was tearful afterwards. I was a line umpire during that match, too. It’s intense work: you have to concentrate all the time, particularly with players like Roger, who hits his cross shots so hard. And when Andy is playing, there’s a different pressure: you don’t want to make a single mistake. One wrong call can throw a player.I started umpiring when I was 15 and managed to get to Wimbledon in that first year, 2002. Before that, I’d been a ball boy, and had enjoyed that responsibility. I came to it through my teacher at school in the Midlands; I was never a player – I was always more interested in football.Umpiring the baseline, as I am in this photograph, is always the hardest: there’s a lot of dust thrown up, and it’s often hard to distinguish between that and chalk. Certain matches are always harder, too. When you have players with a bad-boy image, you have to be on the ball. When Rafael Nadal plays, and you’re umpiring the long line, it’s often hard to see the ball: he seems to stand further out than other players and, of course, is a lefty.When the Olympics came around, Wimbledon was a different place. It had a vibrancy. The crowds were different, the security arrangements were different, and there was much more colour – a lot of pink, instead of the traditional greens and minimal logos. Volunteers had big foam hands to show people where to go. The players wore colours, which at Wimbledon is unheard of. Crowds followed countries instead of players, which meant the outside courts were just as busy, if not more so, than Centre Court. It was the same venue but everything was different. There were still strawberries, though.I had one day off during the tennis fortnight; I went to the Olympic Park and soaked up the atmosphere. I had two tops and had to wash one every day in the bath of my hotel room, hoping it would be dry the following day.He had suddenly got round a player he couldn’t get round before. It was the trigger he needed to go on to win WimbledonEveryone was predicting that Federer would win the men’s gold. The noise at the final was crazy. It’s one of the things I remember most about that day. There was a lot of patriotism from both players’ supporters. If I had been in Andy’s shoes, I would have found it overwhelming, but I think it helped him.Andy won the first set 6-2, which hadn’t happened to Roger for a long time. From then on, I felt the momentum was with Andy; his confidence grew. When you’re umpiring, you can watch the match when the players take breaks, but don’t really get to follow it as it happens; you’re just focused on the next call.Andy won in straight sets. I felt so much relief for him. I remember sitting there, watching him jump in the air – you can tell how delighted he is. With that win, he had suddenly got round a player he couldn’t get round before. The crowd certainly helped, which is not to take anything away from Andy’s playing. It seemed to be the trigger he needed to go on to greater things; he won Wimbledon the following year, the first British male player since 1936. He must have gone into that tournament with a real sense of belief. As told to Hannah BoothIf you would like a comment on this piece to be considered forinclusion on Weekend magazine’s letters page in print, please email weekend@theguardian.com, including your name and address (not for publication).Explore more on these topicsAndy MurraySo long, 2010s: the decade in reviewPhotographyWimbledonTennisOlympic GamesfeaturesEmail linkReuse this content.

Encoder și decoder:

    '''
    inputs = tokenizer(
        input_text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    )


    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=1000,
        min_length=30,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    # Decode output
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

Text rezumat:

Andy Murray beat Roger Federer in a rematch of the Wimbledon final a month earlier . He was tearful afterwards, but the match was the trigger he needed to go on to win Wimbledon the following year . The noise at the final was crazy, but I think it helped him win the gold .

Se observă că un model preantrenat pentru rezumarea unui articol.

În continuare, se vor folosi niște modele generale, preantrenate doar pentru engleză.

Se va folosi inițial o poveste scurtă, pentru a verifica modelele și prompt-urile pe niște date mai simple.

<h2>Varianta 2</h2>

Povestea folosită este:

On a quiet autumn morning, Andrei discovered an old letter hidden in a dusty book in his grandfather's library. He didn't know who had written it, but each line seemed to speak directly to his soul. Curious, he decided to follow the cryptic clues in the message, which lead him to places he would never visit again. Along the way, he met people who seemed to know more than they were letting on, and each conversation deepened his mystery. In a forgotten village, an old woman offered him a rusty key without giving him any explanation. Andrei felt the pieces begin to fit together, although he still didn't understand the full picture. In the evening, arriving in front of an abandoned house, he realized that the journey indicated in the letter ended there. With his heart beating fast, he opened the door using the key he had received. Inside, he found a diary that revealed the story of a forgotten ancestor and a decision that would change the fate of the family. Each page made him rethink his own choices and direction in life. In that moment, Andrei understood that it was not chance that had brought him there, but an unseen legacy. When he left the house, he was no longer that man, but someone ready to write his own chapter.

Prompt-ul folosit:

Summarize the following text into three sentences.
Keep the main character, key events, and final transformation.
Do not add new information.
Text:
{text}

Encoder și decoder:

```
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

outputs = model.generate(
    **inputs,
    max_new_tokens=120,
    num_beams=4,
    no_repeat_ngram_size=3,
    length_penalty=1.0
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Text rezumat:

Write a story about a man who discovers an old letter in his grandfather's library and decides to follow the cryptic cues in the message. Follow the clues, which lead him to places he would never visit again. In a forgotten village, an old woman offered him a rusty key without giving him any explanation. Open the door of an abandoned house and find a diary that revealed the story of an unseen ancestor and a decision that would change the fate of the family. Andrei understood that it was not chance

Se observă faptul că modelul reușește să ofere o câteva idee în legătură cu textul, dar neclare.

<h2>Varianta 3</h2>

Prompt-ul folosit:

Summarize the following story in exactly 2 sentences.

Sentence 1:

- introduce the main character and the discovery

Sentence 2:

- describe the journey and the final realization

Do not add new details. Do not rewrite creatively.

Text:
{text}

Encoder și decoder:

```
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

outputs = model.generate(
    **inputs,
    max_new_tokens=80,
    min_new_tokens=40,
    num_beams=4,
    length_penalty=0.8,
    no_repeat_ngram_size=3,
    early_stopping=True
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Text rezumat:

Introduce the main character and the discovery of an old letter in a dusty book in his grandfather's library. He didn't know who had written it, but each line seemed to speak directly to his soul

Modelul generează la fel, dar textul este mai scurt datorită parametrilor.

<h2>Varianta 4</h2>

Prompt-ul folosit:

Summarize the following text in exactly 3 sentences.

Sentence 1:
Identify the main subject (person, group, or topic) and the key event or idea.

Sentence 2:
Describe the most important actions, developments, or details.

Sentence 3:
State the outcome, implication, or conclusion.

Be concise, factual, and do not add new information.

Text:
{text}

Text rezumat:

Andrei discovers a letter in a dusty book and decides to follow the cryptic clues in the message. He meets people who seemed to know more than they were letting on, and each conversation deepened his mystery.

Modelul începe să genereze mai bine. Acesta identifică persoane și descrie acțiunea pe care acestea o fac.

<h2>Varianta 5</h2>

În acest moment, a început să se folosească un text preprocesat din setul de date.

Textul ales:

One in seven adults and one in eight children may be hooked on ultra-processed foods (UPFs), experts have said, prompting calls for some products to be labelled as addictive. Recent studies have linked UPFs such as ice-cream, fizzy drinks and ready meals to poor health, including an increased risk of cancer, weight gain and heart disease. Global consumption of the products is soaring and UPFs now make up more than half the average diet in the UK and US. Ultra-processed foods: the 19 things everyone needs to know Now researchers say the way some people consume such foods could "meet the criteria for diagnosis of substance use disorder". Behaviours that could meet this criteria include: intense cravings, symptoms of withdrawal, less control over intake, and continued use despite such consequences as obesity, binge eating disorder, poorer physical and mental health, and lower quality of life, they said. Analysis of 281 studies from 36 different countries found that "ultra-processed food addiction" was estimated to occur in 14 percent of adults and 12 percent of children, the researchers wrote in the BMJ. The academics said that if some foods high in carbohydrates and fats were to be officially categorised as "addictive", it could help improve health through changes to social, clinical and political policies."There is converging and consistent support for the validity and clinical relevance of food addiction," said Ashley Gearhardt, the article's corresponding author and a psychology professor at the University of Michigan in the US."By acknowledging that certain types of processed foods have the properties of addictive substances, we may be able to help improve global health."Ultra-processed foods: what are they and what risks do they pose? It would also drive more research in these area of UPF, the authors added. Some experts have recently suggested the products are being unfairly demonised. However, all experts say more research is urgently needed to understand the potential implications of UPF for global health. Co-author Alexandra Di Feliceantonio, assistant professor at the Fralin Biomedical Research Institute in the US, added: "Given how prevalent these foods are - they make up 58 percent of calories consumed in the United States - there is so much we don't know."The researchers, from the US, Brazil and Spain, said: "Refined carbohydrates or fats evoke similar levels of extracellular dopamine in the brain striatum to those seen with addictive substances such as nicotine and alcohol."Based on these behavioural and biological parallels, foods that deliver high levels of refined carbohydrates or added fats are a strong candidate for an addictive substance."The speed in which these foods deliver carbohydrates and fats to the gut could also play a role in their "addictive potential", the authors added. Food additives may also contribute to the "addictiveness of UPFs", they said. While these additives, which are added to food for taste and to "improve the mouth feel" are unlikely to be addictive on their own, they could "become powerful reinforcers of the effects of calories in the gut", they wrote. The academics stressed that not all foods have addictive potential. But they concluded that while more research was needed to determine how exactly UPFs triggered an addictive response, those that were high in refined carbohydrates and fats were "clearly consumed in addictive patterns" and resulted in harmful health outcomes."Ultra-processed foods high in refined carbohydrates and added fats are highly rewarding, appealing, and consumed compulsively and may be addictive," they continued."Behaviours around ultra-processed food may meet the criteria for diagnosis of substance use disorder in some people."Ultra-processed food addiction is estimated to occur in 14 percent of adults and 12 percent of children and is associated with biopsychological mechanisms of addiction and clinically significant problems."Understanding of these foods as addictive could lead to novel approaches in the realm of social justice, clinical care, and policy approaches." The headline and text of this article were amended on 10 October 2023 to make clear this was a report by academics based on a number of previous studies rather than a new study.

Text rezumat:

Some foods high in refined carbohydrates and added fats may have addictive potential, according to a review of 281 studies from around the world. It is based on a number of previous studies.

Modelul generează bine și astfel de texte.

<h2>Varianta 6</h2>

Prompt-ul folosit:

Summarize the following text in exactly 3 sentences.

First, identify the central topic or claim of the text.
Then, determine the most important supporting evidence, especially any statistics, study results, or concrete findings.
Finally, identify the main implication, conclusion, or uncertainty.

Write the summary as follows:

- Sentence 1: main topic and context
- Sentence 2: key evidence or findings (include numbers if present)
- Sentence 3: implications or conclusions

Focus on the most informative elements, not minor details.
Prefer specific facts over general descriptions.
Do not repeat phrases from the original text.
Do not add new information.

Text:
{text}

Text rezumat:

Experts are calling for some processed foods such as ice-cream, fizzy drinks and ready-meals to be labeled "addictive" to help improve global health.

Modelul combinat cu acest prompt generează mai prost ca la testul precedent. Astfel s-a încercat modificarea modelului.

<h2>Varianta 7</h2>

Modelul folosit:

**facebook/bart-large-cnn**

Prompt-ul folosit:
Summarize the following text in exactly 3 sentences.

Sentence 1:
Identify the main subject (person, group, or topic) and the key event or idea.

Sentence 2:
Describe the most important actions, developments, or details.

Sentence 3:
State the outcome, implication, or conclusion.

Be concise, factual, and do not add new information.

Text:
{text}

Text rezumat:

One in seven adults and one in eight children may be hooked on ultra-processed foods (UPFs), experts have said. Recent studies have linked UPFs to poor health, including an increased risk of cancer, weight gain and heart disease. Global consumption of the products is soaring and UPFs now make up more than half the average diet in the UK and US.

Modelul rezumă bine textul, respectă cerințele primite în prompt și oferă informații importante din text.

<h2>Varianta 8</h2>

Prompt-ul folosit:
Summarize the following text in exactly 3 sentences.

Requirements:

- You must write exactly 3 sentences.
- The summary must include:
  • at least one statistic or numerical fact
  • at least one health impact or risk
  • the broader context or scale of the issue

Structure:

- Sentence 1: main topic and key claim
- Sentence 2: important evidence (include numbers)
- Sentence 3: implications or broader significance

Rules:

- Be concise and factual.
- Do not add new information.
- Avoid repeating phrases from the original text.
- Prioritize specific facts over general statements.

Text:
{text}

Text rezumat:

One in seven adults and one in eight children may be hooked on ultra-processed foods (UPFs), experts have said. Recent studies have linked UPFs to poor health, including an increased risk of cancer, weight gain and heart disease. Researchers say the way some people consume such foods could "meet the criteria for diagnosis of substance use disorder"

Modelul rezumă la fel de bine și în varianta trecută.

<h2>Varianta 9</h2>

Modelul folosit:

**google/pegasus-cnn_dailymail**

Prompt-ul folosit:
Summarize the following text in exactly 3 sentences.

Requirements:

- You must write exactly 3 sentences.
- The summary must include:
  • at least one statistic or numerical fact
  • at least one health impact or risk
  • the broader context or scale of the issue

Structure:

- Sentence 1: main topic and key claim
- Sentence 2: important evidence (include numbers)
- Sentence 3: implications or broader significance

Rules:

- Be concise and factual.
- Do not add new information.
- Avoid repeating phrases from the original text.
- Prioritize specific facts over general statements.
- If multiple important aspects are present, prioritize the one that best explains why the topic matters.

Text:
{text}

Text rezumat:

group waye growth herHi years host With first find take good must go her already In need during herHi taken care – me well onlyAwesome months first she where New In her need me well husband four number In IfHi years me well

Modelul rezumă prost. Rezumatul nu are legătură cu textul inițial și propozițiile nu au sens.

Varianta finală aleasă a fost aceasta:

Model ales:

**facebook/bart-large-cnn**

Prompt ales:

Summarize the following text in exactly 3 sentences.

Sentence 1:
Identify the main subject (person, group, or topic) and the key event or idea.

Sentence 2:
Describe the most important actions, developments, or details.

Sentence 3:
State the outcome, implication, or conclusion.

Be concise, factual, and do not add new information.

Text:
{text}

Encoder și decoder:

```
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

outputs = model.generate(
    **inputs,
    max_new_tokens=80,
    min_new_tokens=40,
    num_beams=4,
    length_penalty=0.8,
    no_repeat_ngram_size=3,
    early_stopping=True
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Această combinație a fost selectată deoarece a oferit cele mai bune rezultate din punct de vedere al:

coerenței
clarității
respectării instrucțiunilor
păstrării informațiilor relevante din text

Comparativ cu celelalte variante testate, această soluție a generat rezumate mai stabile și mai apropiate de conținutul sursă, reducând semnificativ riscul de halucinație sau de deviere semantică. În plus, cealaltă variantă care a oferit rezultate bune pe textul din setul de date a halucinat în momentul în care trebuit să ofere rezumatul textului inițial, cel cu o poveste.

<h3>Limitări</h3>

- textul de intrare este trunchiat la o lungime maximă (max_length=1024), ceea ce înseamnă că articolele foarte lungi pot fi rezumate doar parțial
- prompt-uri prea generale sau prea restrictive pot duce la rezultate incomplete, vagi sau nenaturale
- chiar dacă prompt-ul cere exact 3 propoziții, modelul nu respectă întotdeauna perfect această constrângere
- controlul este indirect și depinde atât de prompt, cât și de parametrii de generare
- modelul poate păstra ideea generală a textului, dar poate omite cifre, rezultate sau detalii importante
- risc de halucinație sau reformulare inexactă
- evaluarea rezumatului a fost realizată prin inspecție manuală

<h3>Posibile îmbunătățiri</h3>

- articolele lungi pot fi împărțite în segmente mai mici, rezumate separat, iar apoi combinate într-un rezumat final mai complet
  evaluare automată cu metrici dedicate
- dacă se construiește un set de referință, se pot utiliza metrici precum ROUGE pentru a compara mai obiectiv variantele de sumarizare
- prompt engineering mai atent poate îmbunătăți consistența rezumatelor

Metode de rulare:

Aplicația se poate rula pornind din două pipeline-uri:

- din main.py, unde pornește preprocesarea dataset-ului, antrenarea și testarea pe dataset după cum au fost împărțite
  se recomandă rularea doar în cazul care se dorește o antrenare a unui model nou sau reantrenare a unui model deja utilizat

Comanda pentru rulare:

```
python main.py
```

- din example_run.py, unde se face clasificarea și sintetizarea unui singur text, ce poate fi din sau din afara dataset-ului

Comanda pentru rulare:

```
python example_run.py
```
