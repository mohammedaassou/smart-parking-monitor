# Smart Parking Occupancy Detection & Alert System — Documentation d’Architecture

## 1. Introduction et Objectifs

Le système **Smart Parking Occupancy Detection & Alert System** détermine automatiquement l’occupation des places d’un parking à partir de vidéos enregistrées, met à jour les tableaux de bord **Grafana**, déclenche des alertes e-mail via **Resend** lorsqu’un seuil de capacité est dépassé et archive l’historique d’utilisation dans **PostgreSQL**.

### 1.1. Vue d’ensemble des exigences

Le système est structuré autour d’une notation unique **`R1` à `R18`** distinguant le cœur académique livré (**V1 — Vidéo enregistrée, Pipeline DL unifié, Grafana & E-mail**) et d’éventuelles extensions temps réel (**V2 — Évolutions futures optionnelles**) :

- **V1 — Système cible simplifié (`R1`–`R7`, `R14`–`R18`) :**

- Préparation des zones (`1 masque par vue caméra` via `desktop_front_app` / `spot_helpers.py` ou `mask.png`) et analyse de **vidéos enregistrées `.mp4`**.

- Évaluation Deep Learning hors-ligne (`models_training/` + **MLflow**) pour `YOLOPredictor` (**YOLOv8 + IoU** : `yolov8n-obb.pt` en vue aérienne, `yolov8n.pt` en vue CCTV) via le contrat `SpotPredictor` avant promotion **`@champion`** (`F1 ≥ 0,90`).

- Architecture backend légère sans interface web HTML/JS personnalisée : API REST **FastAPI** structurée (`api/`, `services/`, `db/`) + bus **MQTT** + persistance **PostgreSQL** + alertes e-mail **Resend** + tableaux de bord **Grafana** (compteurs directs et courbes historiques) + export vidéo `.mp4` annoté optionnel (rectangles verts/rouges).

- **V2 — Évolutions futures optionnelles (`R8`–`R13`) :** ajout ultérieur de caméras IP/RTSP en direct, détection de perte de flux `> 10 s` (`unknown`), lissage multi-frames (`R10`), reconnexion automatique flux et moyennes pondérées. *(Note : le maintien temporaire et l’hystérésis `R11` sont déjà pris en charge dans `AlertEngine`.)*

| ID | Exigence | Version | Critère d’acceptation |
|----|----|----|----|
| R1 | Définir et persister les zones des places (`1 masque par caméra`, section `Draw Spots` de `desktop_front_app/` + `spot_helpers.py` ou API) avec `spot_id` unique, en refusant les doublons. | V1 (Must) | Les zones sont rechargées après redémarrage ; tout `spot_id` dupliqué est refusé (`HTTP 400`). |
| R2 | Analyser une vidéo `.mp4` à angle fixe et attribuer l’état `occupied` ou `vacant` à chaque place via le contrat `SpotPredictor` (`@champion`), avec horodatage. | V1 (Must) | Chaque observation produite contient `spot_id`, `state` (`occupied`/`vacant`) et `observed_at`. |
| R3 | Afficher dans **Grafana** les places libres, occupées et le taux d’occupation (`100 × occupées / total`), avec export `.mp4` annoté optionnel (rectangles verts/rouges). | V1 (Must) | Pour 8 places occupées sur 10, Grafana affiche 8 occupées, 2 libres et 80 % ; la vidéo exportée trace les cadres verts/rouges. |
| R4 | Transmettre chaque observation via **MQTT** sans altération (`spot_id`, `state`, `observed_at`) vers le stockage et le moteur d’alerte. | V1 (Must) | Une observation publiée sur MQTT est persistée en base et évaluée pour les alertes sans modification de ses champs. |
| R5 | Configurer un seuil d’occupation et émettre une notification e-mail unique (**Resend**, journalisée dans `alert_events`) lors de son franchissement. | V1 (Must) | Avec seuil à 90 %, le passage de 80 % à 90 % déclenche 1 e-mail et 1 trace DB ; le maintien à 90 % ne répète pas l’alerte. |
| R6 | Conserver un historique persistant en base en distinguant parking, session, temps vidéo (`video_time_sec`) et date de traitement (`processed_at`). | V1 (Must) | Les observations restent consultables après redémarrage ; une relecture vidéo ne se confond pas avec une nouvelle capture. |
| R7 | Permettre de consulter l’évolution du taux d’occupation et l’historique des alertes sur une période valide dans **Grafana** (ou `GET /api/history`). | V1 (Must) | Le graphique n’affiche que les observations de la période choisie ; une période invalide retourne une erreur explicite (`HTTP 400`). |
| R8 | Analyser un flux vidéo en direct depuis un serveur distant (RTSP/HTTP) ou une caméra IP fixe. | V2 (Future) | Une entrée puis une sortie sur le flux distant sont reflétées dans Grafana. |
| R9 | Signaler toute perte de flux `> 10 s`, marquer les états périmés comme `unknown` (jamais comptés comme libres) et suspendre les alertes de taux global. | V2 (Future / Sûreté active) | Si des places sont marquées `unknown`, le calcul de taux est suspendu et aucune alerte Resend n’est émise. |
| R10 | Confirmer un changement d’occupation sur un nombre configurable `N` d’observations concordantes successives. | V2 (Future) | Avec 3 observations requises, un faux positif isolé sur 1 trame ne bascule pas l’état. |
| R11 | Gérer une durée de maintien (`hold_seconds`) au-dessus du seuil et un seuil distinct de réactivation (`reactivation_pct`) des alertes. | V1 / V2 (Must) | Avec seuil 90 % maintenu `10 s` et réactivation `< 80 %`, un seul e-mail est envoyé par épisode de saturation. |
| R12 | Reprendre automatiquement les échanges interrompus avec le broker MQTT, la base ou la source vidéo. | V1 (MQTT) / V2 (Flux) | Après coupure de `mosquitto`, la reconnexion automatique reprend l’envoi des observations. |
| R13 | Présenter dans Grafana l’occupation moyenne pondérée par la durée, par heure et par jour, en excluant les intervalles `unknown`. | V2 (Future) | Les moyennes horaires/journalières correspondent au calcul pondéré par durée attendu. |
| R14 | Réserver les modifications de configuration (`spots`, source vidéo, seuils d’alerte) aux administrateurs authentifiés (`username` / `password`). | V1 (Must) | Un appel non authentifié à `PUT /api/spots` ou `PUT /api/settings` est refusé (`HTTP 401/403`). |

Tableau 1. Exigences fonctionnelles et règles métier (`R1`–`R14`) {.tableblock .frame-all .grid-all .stretch}

|  |  |
|----|----|
|  | **Hors périmètre :** la réservation de places, le paiement, la reconnaissance automatique des plaques d’immatriculation et le développement d’une interface web HTML/JS personnalisée (remplacée par **Grafana** + **Swagger `/docs`**) ne font pas partie de ce système. |

### 1.2. Objectifs de qualité

Les objectifs de qualité mesurables suivants (`R15`–`R18`) guident les choix d’architecture et servent de critères d’acceptation :

| ID | Objectif qualité | Motivation et critère mesurable | Version |
|----|----|----|----|
| R15 | **Précision & Évaluation DL** | Évaluer nos variantes `YOLOPredictor` (**YOLOv8 + IoU** : `yolov8n-obb.pt` / `yolov8n.pt` via `models_training/evaluate.py`) sur un jeu de test vérifié (`models_training/build_dataset.py`) dans **MLflow** ; le modèle `@champion` doit viser **F1-score ≥ 0,90** sur `occupied` (avec Precision, Recall et matrice de confusion). | V1 |
| R16 | **Réactivité** | Une observation extraite d’une trame `.mp4` doit être persistée en base et éligible aux alertes en **≤ 3 s** (95 % des cas) et visible au rafraîchissement **Grafana** (`5 s`). | V1 |
| R17 | **Stabilité d’exécution** | Traiter l’intégralité des séquences vidéo `.mp4` de démonstration sans fuite mémoire ni arrêt inattendu des conteneurs. | V1 |
| R18 | **Reproductibilité** | Permettre l’installation et l’exécution complètes sur macOS, Windows ou Linux via `uv` (`pyproject.toml`) et **Docker Compose**. | V1 |

### 1.3. Parties prenantes

| Rôle | Besoins et attentes | Interface principale |
|----|----|----|
| **Conducteur / Opérateur** | Consulter rapidement le nombre de places libres, l’occupation par place et le taux global sans code complexe. | Tableaux de bord **Grafana** (`localhost:3000`) |
| **Gestionnaire de parking** | Suivre l’occupation, analyser les périodes chargées (`R7`), consulter l’historique des alertes et recevoir les e-mails de saturation (`R5`, `R11`). | **Grafana** & E-mails **Resend** |
| **Administrateur** | S’authentifier (`username` / `password`, `R14`), dessiner le masque caméra dans `desktop_front_app/` (`Draw Spots`), charger les zones (`R1`), choisir la vidéo `.mp4` et régler les seuils. | App desktop `desktop_front_app/` + **FastAPI Swagger UI** (`localhost:8000/docs`) |
| **Professeur / Évaluateur (Deep Learning)** | Vérifier la méthodologie DL (préparation des manifestes vérifiés, évaluation `YOLOPredictor` + `IoU`, métriques Precision/Recall/F1, matrice de confusion et registre `@champion`) et la démonstration exécutable. | **MLflow UI** (`localhost:5001`), **Grafana**, app `start:app` / `.mp4` annoté et documentation |

## 2. Contraintes d’Architecture

Cette section recense les contraintes techniques, organisationnelles et les conventions qui encadrent la conception du système.

### 2.1. Contraintes techniques

| ID | Contrainte | Contexte et justification |
|----|----|----|
| TC1 | **Caméra à angle fixe (1 masque par vue)** | Les zones de places (`spots`) sont définies en pixels sur une vue caméra fixe (`mask.png` / `spots.json`). Plusieurs vidéos d’un même parking (matin, pluie, nuit) partagent le même masque ; seul un changement d’angle caméra nécessite un nouveau masque (`R1`). |
| TC2 | **Exécution locale sur vidéos enregistrées `.mp4`** | Le projet s’exécute sans matériel caméra IP ni simulateur 3D lourd (CARLA) en lisant des fichiers `.mp4` placés dans `data/videos/`. |
| `TC3` | **Écosystème Python unifié (`uv`)** | L’évaluation hors-ligne (`models_training`), le service de vision (`vision_service` : OpenCV, Ultralytics YOLO, Shapely), l’application desktop (`desktop_front_app` : CustomTkinter) et le backend (`FastAPI`, SQLAlchemy) partagent un unique `pyproject.toml` + `uv.lock` (`R18`). |
| `TC4` | **Jeu d’évaluation indépendant par vidéo** | Les manifestes d’évaluation générés par `models_training/build_dataset.py` (`R15`) sont vérifiés visuellement (`review_*.jpg`) et issus de séquences vidéo distinctes des réglages initiaux afin d’éviter toute surévaluation. |
| TC5 | **Maîtrise du stockage local (hors Git)** | Les vidéos `.mp4`, images découpées (`data_/`), poids `.pt` et artefacts MLflow sont exclus de Git (`.gitignore`) et conservés localement (échantillonnage `.jpg` espacé de quelques secondes et volume Docker `mlflow_data`). |
| TC6 | **Sécurité des routes d’administration (`R14`)** | Toute route modifiant les places, la source vidéo ou les seuils exige une authentification `username` / `password` validée côté serveur. |

### 2.2. Contraintes organisationnelles

| ID | Contrainte | Contexte et justification |
|----|----|----|
| OC1 | **Simplicité et maintenabilité** | Pas d’interface web HTML/JS sur mesure ni de streaming temps réel complexe (WebSocket / MJPEG / SSE) : **Grafana** et **Swagger `/docs`** couvrent l’ensemble des besoins visuels et d’administration. |
| OC2 | **Justification des choix technologiques** | Chaque brique retenue (PyTorch/YOLO, MLflow, FastAPI, MQTT, PostgreSQL, Grafana, Resend) remplit un rôle précis et documenté. |
| OC3 | **Traçabilité Docs ↔ Code** | Toute modification de structure, de contrat ou de décision d’architecture (ADR) doit être synchronisée dans `docs/src/` et recompilée via `./docs/build.sh` avec passage complet de `uv run pytest`. |

### 2.3. Conventions

| ID | Convention | Détail |
|----|----|----|
| C1 | **Documentation d’architecture structurée** | Documentation technique en français rédigée en **AsciiDoc (`.adoc`)**, schémas **Draw.io** et compilée en HTML et PDF. |
| C2 | **Notation unifiée des exigences** | Notation unique **`R1` à `R18`** tracée à travers toute la documentation et les tests automatisés. |
| `C3` | **Contrat modèle & états normalisés** | Tout prédicteur conforme à `SpotPredictor` (`YOLOPredictor`) retourne `{spot_id, state, confidence}` avec `state` dans `{occupied, vacant}` (`unknown` réservé si aucun état valide n’est reçu). |

## 3. Contexte et Périmètre

Cette section délimite la frontière du système Smart Parking vis-à-vis des utilisateurs, des fichiers vidéo, du pipeline Deep Learning et des services externes.

### 3.1. Contexte métier

![Contexte métier](docs/images/03_business_context.png)

Figure 1. Contexte métier du système Smart Parking

- **Fichiers Vidéo `.mp4` & Masque Caméra :** fournissent les séquences enregistrées par parking (`1 masque par vue caméra`, créé ou extrait via `desktop_front_app/` et `spot_helpers.py`).

- **Administrateur :** se connecte dans `desktop_front_app/` (`POST /auth/login`), dessine les zones dans la section `Draw Spots` (sauvegardées via `PUT /api/spots`), sélectionne la vidéo active et configure les seuils d’alerte (`R1`, `R14`).

- **Conducteur / Gestionnaire :** consulte la disponibilité en quasi temps réel (places libres, occupées, taux `%`), l’historique par période (`R7`) et le journal des alertes dans **Grafana** (`localhost:3000`).

- **Professeur / Évaluateur :** inspecte les métriques (`Precision`, `Recall`, `F1-score`) et les matrices de confusion des modèles YOLO (`yolov8n.pt`, `yolov8n-obb.pt`) dans **MLflow** (`localhost:5001`), et vérifie visuellement le fichier `.mp4` annoté généré.

- **Resend (service e-mail externe) :** reçoit les appels API du backend pour envoyer un e-mail au gestionnaire lors d’un dépassement durable de capacité (`R5`, `R11`).

### 3.2. Contexte technique

![Contexte technique](docs/images/03_technical_context.png)

Figure 2. Contexte technique et protocoles d’échange

| Interface | Émetteur → Récepteur | Protocole / Format | Rôle et contenu échangé |
|----|----|----|----|
| **Données & Évaluation** | Vidéos `.mp4` / `mask.png` → `models_training` → `mlflow-server` | Python / HTTP (`mlflow-artifacts:/`) | Extraction d’images de test, benchmark `YOLOPredictor` (`yolov8n.pt` / `yolov8n-obb.pt`) et promotion `@champion` (`R15`). |
| **Acquisition vidéo** | Fichier `.mp4` (`./data`) → `vision-service` | OpenCV (`cv2.VideoCapture`) | Lecture image par image de la vidéo enregistrée et export optionnel d’une vidéo `.mp4` annotée (vert/rouge). |
| **Administration API** | Admin \<→ `backend` (FastAPI) | HTTP/HTTPS REST + Cookie JWT (`Swagger /docs`) | Login `username` / `password` (`R14`), configuration `spots` (`R1`), source vidéo et seuils d’alerte (`R5`, `R11`). |
| **Bus d’événements** | `vision-service` → `mosquitto` → `backend` | MQTT (JSON, QoS 1) | Publication des observations `{spot_id, state, confidence, video_time_sec, observed_at, session_id}` sans altération (`R4`). |
| **Stockage & Analytique** | `backend` \<→ `PostgreSQL` ← `Grafana` | SQL (TCP) | Persistance des configurations, comptes Admin, historique des observations (`R6`) et requêtes temps réel/périodiques Grafana (`R3`, `R7`). |
| **Notification e-mail** | `backend` (`AlertEngine`) → API **Resend** | REST HTTPS (JSON + clé API) | Envoi d’e-mails d’alerte de saturation avec hystérésis (`R5`, `R11`). |

## 4. Stratégie de Solution

Pour rester simple, maintenable et rigoureux sur le plan Deep Learning, le système repose sur **quatre piliers** clairs :

### 4.1. 1. Un prédicteur unique et simple : `YOLOPredictor` (`YOLOv8 + IoU`)

Le système repose sur un contrat prédictif léger et direct :

```highlight
predict(frame, spots) -> [{spot_id, state ("occupied" | "vacant"), confidence}]
```

- **`YOLOPredictor` (`YOLOv8 + IoU`, défaut production `ADR-01`) :** détecte tous les véhicules sur l’image complète (`yolov8n-obb.pt` en vue aérienne ou `yolov8n.pt` en vue CCTV inclinée) puis calcule le chevauchement **IoU** ([Ressources](#section-resources)) avec les polygones de places (`R2`). Ne nécessite aucun réentraînement quand les places changent.

### 4.2. 2. Boucle MLOps complète via MLflow (`R15`)

- Le module hors-ligne `models_training/` génère les trames, vignettes (`empty/` / `not_empty/`) et manifestes d’évaluation depuis une vidéo + un masque ou `spots.json` (`build_dataset.py`), évalue les modèles YOLO sur le **même jeu de test** (`evaluate.py`) et enregistre toutes les expériences dans **MLflow** (`Precision`, `Recall`, `F1-score`, `confusion_matrix.png`).

- Seul un modèle franchissant la porte qualité **`F1 ≥ 0,90`** est promu **`@champion`** dans le **MLflow Model Registry** (stocké localement via `--serve-artifacts` dans le volume Docker `mlflow_data`).

- Au démarrage, `vision-service` télécharge automatiquement le modèle **`@champion`** depuis MLflow.

### 4.3. 3. Découplage MQTT et Backend en couches claires (`api/`, `services/`, `db/`)

- **`vision-service`** lit la vidéo `.mp4`, produit les observations via `@champion`, génère optionnellement une vidéo `.mp4` annotée (vert/rouge) et publie sur **MQTT** (`mosquitto`, `R4`).

- **`backend`** est organisé en trois couches lisibles sans code HTML/JS :

- `api/` : endpoints REST (`auth`, `config`, `history`) documentés automatiquement par Swagger (`/docs`) et protégés par authentification (`R14`).

- `services/` : worker MQTT, hachage/JWT (`security`) et moteur d’alertes (**Resend** + hystérésis `R5`, `R11`).

- `db/` : modèles SQLAlchemy et requêtes **PostgreSQL** (`R1`, `R6`).

### 4.4. 4. Grafana comme unique tableau de bord (`R3`, `R7`)

- Au lieu de développer une application web front-end complexe (WebSockets / SSE / MJPEG / cache RAM `live_state`), **Grafana** lit directement **PostgreSQL** avec rafraîchissement automatique (`5 s`) pour afficher :

- Le taux d’occupation instantané (jauge `%`), le décompte libre/occupé et l’état détaillé par place (`P-01`, `P-02`, …​).

- Les courbes historiques filtrables par date (`R7`) et le journal des alertes e-mail envoyées (`alert_events`).

### 4.5. Alignement Stratégie ↔ Exigences

| Objectif | Moyen architectural principal |
|----|----|
| **Précision & Évaluation (`R15`)** | `YOLOPredictor` (`YOLOv8 + IoU`) évalué sous manifeste fixe et suivi **MLflow** (`F1 ≥ 0,90`, `@champion`). |
| **Simplicité d’interface (`R1`, `R3`, `R7`)** | App desktop `desktop_front_app/` (`Draw Spots` + auth) & `spot_helpers.py`, **Swagger `/docs`** pour l’admin, **Grafana** comme dashboard unique et `.mp4` annoté pour la démo. |
| **Alertes fiables (`R5`, `R11`)** | `AlertEngine` avec `threshold_pct`, `hold_seconds`, `reactivation_pct` et envoi e-mail via **Resend**. |
| **Reproductibilité (`R18`)** | Dépendances gérées uniquement par `pyproject.toml` / `uv.lock` et stack orchestrée via `docker-compose.yml`. |

## 5. Vue des Blocs de Construction

Cette section décrit l’architecture statique du système **Smart Parking** avec une correspondance **1-pour-1** entre les blocs conceptuels et l’arborescence réelle du code source (`models_training/`, `vision_service/`, `desktop_front_app/`, `backend/`).

### 5.1. Niveau 1 — Vue boîte blanche de `smart-parking`

Le système sépare clairement l'**évaluation hors-ligne** (`models_training` → `mlflow-server`) de la **chaîne d’exécution Docker** (`vision-service` → `mqtt-broker` → `backend-api` → `postgresql-db` → `grafana-analytics`) et du client local **`desktop_front_app/`** :

![Niveau 1 smart-parking](docs/images/5_1_level1_architecture.png)

Figure 3. Niveau 1 — Blocs de construction principaux de smart-parking

| Bloc de construction | Responsabilité | Exigences |
|----|----|----|
| **models-training** (`models_training/`) | Pipeline hors-ligne léger : génère `frames/`, vignettes (`empty/`, `not_empty/`) et `manifest.json` depuis vidéo + masque ou `spots.json` (`build_dataset.py`), benchmark `YOLOPredictor` sur jeu de test et promeut **`@champion`** dans MLflow si `F1 ≥ 0,90`. | `R15` |
| **mlflow-server** (`infra/mlflow/`) | Serveur **MLflow** Tracking & Model Registry (`--serve-artifacts`) stockant les métriques, matrices de confusion et poids `.pt` YOLO dans `mlflow_data`. | `R15`, `R18` |
| **vision-service** (`vision_service/`) | Service headless : lit la vidéo `.mp4`, charge le modèle YOLO `@champion` (`YOLOPredictor`), produit les observations `{spot_id, state, confidence, video_time_sec}`, exporte optionnellement un `.mp4` annoté, publie sur MQTT et expose les helpers masques (`spot_helpers.py`). | `R1`–`R4`, `R16`, `R17` |
| **mqtt-broker** (`mosquitto`) | Broker **Eclipse Mosquitto** assurant la transmission asynchrone et découplée des observations JSON entre `vision-service` et `backend-api`. | `R4`, `R12` |
| **backend-api** (`backend/`) | Service **FastAPI** structuré en couches (`api/`, `services/`, `db/`) : authentification Admin (`username`/`password`), gestion REST des places et seuils, consommation MQTT, stockage PostgreSQL et alertes e-mail **Resend**. | `R1`, `R4`–`R7`, `R11`, `R14` |
| **postgresql-db** (`postgres`) | Base relationnelle persistante stockant parkings, places (`spot_id`), observations horodatées (`video_time_sec` & `processed_at`), règles/journaux d’alertes et comptes Admin. | `R1`, `R6` |
| **grafana-analytics** (`grafana`) | Unique tableau de bord utilisateur (lecture seule sur PostgreSQL, rafraîchissement `5 s`) : taux d’occupation courant, places libres/occupées, détail par place, historique par période et journal des alertes. | `R3`, `R7` |

Tableau 2. Blocs contenus (Niveau 1) {.tableblock .frame-all .grid-all .stretch}

### 5.2. Niveau 2 — Structure exacte du code (`models_training`, `vision_service`, `desktop_front_app`, `backend`)

Chaque bloc applicatif est découpé en modules courts à responsabilité unique :

![Niveau 2 modules internes](docs/images/5_2_level2_modules.png)

Figure 4. Niveau 2 — Modules internes et structure du code

#### 5.2.1. 1. `models_training/` — Évaluation YOLO hors-ligne

[TABLE]

#### 5.2.2. 2. `vision_service/` — Service d’inférence vidéo

[TABLE]

#### 5.2.3. 3. `backend/` — API REST structurée en 3 couches (`api/`, `services/`, `db/`)

| Couche / Module | Rôle et responsabilités | Interfaces / Détails |
|----|----|----|
| `main.py` & `config.py` | Point d’entrée FastAPI : initialise PostgreSQL, lance `MQTTConsumerWorker` au démarrage et monte les routeurs de `api/` (avec documentation interactive native Swagger `/docs`). | `GET /health`, `/docs` |
| `api/auth.py` | Endpoints d’authentification administrateur (`R14`) par `username` / `password` et cookie JWT HttpOnly. | `POST /auth/login`, `/auth/logout`, `GET /auth/me` |
| `api/config.py` | Routes protégées Admin pour définir les zones (`spot_id` unique, `R1`), la source vidéo `.mp4` et les règles d’alerte (`R5`, `R11`). | `GET/PUT /api/spots`, `GET/PUT /api/settings` |
| `api/live.py` & `api/schemas.py` | Endpoints REST de consultation instantanée / historique et schémas Pydantic de validation. | `GET /api/status`, `GET /api/history` (`R7`) |
| `services/security.py` | Hachage sécurisé `bcrypt`, création/vérification de jetons JWT et dépendance `require_admin`. | Sécurité applicative (`R14`) |
| `services/mqtt_worker.py` | S’abonne à `parking//spots//state` avec reconnexion auto (`R12`), persiste chaque observation dans PostgreSQL (`R4`, `R6`) et appelle `AlertEngine`. | Worker thread MQTT → DB |
| `services/alerts.py` | Évalue `threshold_pct`, `hold_seconds` et `reactivation_pct` (hystérésis `R5`, `R11`), bloque les alertes si état `unknown` et envoie l’e-mail via **Resend** (`ResendNotifier`). | API HTTPS `resend` + table `alert_events` |
| `db/session.py`, `db/models.py`, `db/repository.py` | Moteur SQLAlchemy, modèles ORM (`parkings`, `spots`, `observations`, `alert_rules`, `alert_events`, `admin_users`) et requêtes `ParkingRepository`. | SQLAlchemy → PostgreSQL |

#### 5.2.4. 4. `desktop_front_app/` — Client desktop externe (CustomTkinter)

Lancé via `uv run start:app` sur la machine hôte, ce client réutilise directement les modules `vision_service` (`registry.load_predictor`, `FrameAnnotator`, `MQTTPublisher`, `spot_helpers`) sans dupliquer la logique d’inférence.

| Sous-package / Module | Rôle et responsabilités | Interfaces / Détails |
|----|----|----|
| `main.py` & `state.py` | Contrôleur `ParkingDesktopApp`, boucle de rendu `1x` sécurisée et état partagé thread-safe `AppState`. | Point d’entrée `start:app` (`pyproject.toml`) |
| `sections/` (`login_section.py`, `draw_section.py`, `live_section.py`) | Écran d’authentification Admin (`R14`), éditeur interactif `Draw Spots` (rectangles + import `mask.png`) et vue `Live Occupancy` annotée en temps réel. | Tkinter / CustomTkinter |
| `components/` (`navbar.py`, `model_controls.py`, `status_pills.py`) | Barre de navigation, contrôles de lecture (`Play`/`Pause`, vitesse `0.5x`–`2x`, `Auto-Restart`, bascule MQTT, badge lecture seule `Model: parking-models@champion`) et compteurs live. | Composants UI réutilisables |
| `services/` (`auth_client.py`, `spots_io.py`, `playback.py`, `inference.py`) | Client JWT `/auth/login`, persistance `spots.json` + `mask.png` + `PUT /api/spots`, lecteur `.mp4` temps réel et worker d’inférence chargeant uniquement `@champion` via `vision_service.registry.load_predictor`. | HTTP + MQTT (`1883`) + MLflow (`5001`) |

## 6. Vue d’Exécution

Cette section décrit les deux workflows d’exécution : la **chaîne Deep Learning hors-ligne** (préparation → entraînement → MLflow) et le **scénario d’exécution vidéo & alerte** (vision → MQTT → PostgreSQL → Grafana & Resend).

### 6.1. Scénario 1 — Évaluation Deep Learning hors-ligne (`models_training` → MLflow)

1.  **Définition du masque caméra :** l’administrateur se connecte dans `desktop_front_app/` (`Draw Spots`) pour dessiner sur la 1ʳᵉ image ou importer un masque `mask.png` existant via `spot_helpers.py` (`1 masque par vue caméra`).

2.  **Préparation du jeu d’évaluation (`build_dataset.py`) :** des trames représentatives d’une vidéo `.mp4` et son masque (`mask.png`) ou `spots.json` sont échantillonnées dans `frames/`, avec découpe des vignettes `empty/` et `not_empty/` et génération de `manifest.json` (`build_dataset`, avec vérification visuelle des `review_*.jpg` pour garantir un jeu de test fiable `TC4`).

3.  **Entraînement & Benchmark (`train.py` → `evaluate.py`) :**

    - Optionnellement, `train.py` entraîne `ParkingCNN` sur les vignettes `empty/` et `not_empty/` (`models_training/artifacts/parking_cnn_best.pt`).

    - `evaluate_manifest` évalue soit `YOLOPredictor` (`yolov8n-obb.pt` / `yolov8n.pt`), soit `CNNPredictor` (`--predictor cnn`) sur le **même** `manifest.json` via `SpotPredictor.predict(frame, spots)`.

4.  **Promotion MLflow (`R15`) :** les métriques (`Precision`, `Recall`, `F1-score`) et `confusion_matrix.png` sont journalisées dans **MLflow** (`localhost:5001`). Le meilleur modèle atteignant `F1 ≥ 0,90` téléverse ses poids `.pt` et reçoit l’alias **`@champion`**.

### 6.2. Scénario 2 — Exécution nominale : Vidéo enregistrée, Stockage, Alerte e-mail et Grafana

Ce scénario illustre le traitement d’un parking de 10 places (`P-01` à `P-10`), avec seuil d’alerte à `90 %` :

![Scénario nominal](docs/images/6_1_nominal_flow.png)

Figure 5. Scénario nominal — De l’authentification Admin jusqu’à l’alerte Resend et Grafana

1.  **Configuration (Admin via `/docs`) :** l’administrateur se connecte (`POST /auth/login`, `R14`), enregistre les 10 places (`PUT /api/spots`, `R1`) et configure le seuil à `90 %` + e-mail destinataire (`PUT /api/settings`, sauvegardés dans PostgreSQL).

2.  **Inférence `@champion` (`vision-service` ou `start:app`) :** au démarrage, `registry.py` charge **`@champion`** (`YOLOPredictor` depuis `predictors.py` ou `CNNPredictor` depuis `cnn_predictor.py`) depuis MLflow. `capture.py` lit la vidéo `.mp4`, détermine l’état de chaque place (`R2`) et `annotator.py` écrit optionnellement la vidéo `.mp4` annotée (vert/rouge, `R3`).

3.  **Diffusion MQTT (`R4`) :** pour chaque place observée, `publisher.py` publie `{spot_id: "P-09", state: "occupied", video_time_sec, observed_at, session_id}` sur **Mosquitto**.

4.  **Persistance & Alerte (`backend`) :** `MQTTConsumerWorker` enregistre l’observation dans **PostgreSQL** (`R6`). Le taux atteignant `90 %` (9 occupées sur 10), `AlertEngine` déclenche **1 e-mail via Resend** et journalise l’événement dans `alert_events` (`R5`, `R11` : aucune répétition tant que le taux ne repasse pas sous `reactivation_pct`).

5.  **Consultation dans Grafana (`localhost:3000`) :** le tableau de bord Grafana (rafraîchissement `5 s`) affiche la jauge `90 %`, le détail des 10 places, l’évolution historique sur la période choisie (`R7`) et l’historique des alertes envoyées.

### 6.3. Extension future (V2) — Surveillance temps réel & perte de flux (`R8`–`R10`, `R12`)

![Scénario perte de flux et reprise](docs/images/6_2_stream_loss_recovery.png)

Figure 6. Scénario d’évolution V2 — Perte de flux vidéo, passage en état unknown et reprise automatique

Dans une future évolution connectée à une caméra IP/RTSP en direct (`R8`), si aucune image n’est reçue pendant `> 10 s`, les places basculeront à l’état `unknown` (`R9`) : la sécurité déjà intégrée dans `AlertEngine` empêche alors le calcul d’un taux trompeur et suspend les e-mails Resend jusqu’au retour automatique du flux (`R12`).

## 7. Vue de Déploiement

Le système est déployé localement de manière reproductible (`R18`) sur **macOS**, **Windows** ou **Linux** via **Docker Compose** pour les services applicatifs et **uv** (`pyproject.toml` / `uv.lock`) pour l’évaluation YOLO, l’app desktop CustomTkinter et les outils locaux (`models_training`, `desktop_front_app`, `spot_helpers.py`).

![Vue de déploiement](docs/images/7_1_deployment.png)

Figure 7. Vue de déploiement — Stack Docker Compose, MLflow et exécution locale

### 7.1. Services Docker Compose

| Conteneur | Rôle et configuration | Ports / Volumes |
|----|----|----|
| `vision-service` | Exécute `capture.py`, `registry.py` (`@champion`), `predictors.py` (`YOLOPredictor`), `annotator.py` (`.mp4` annoté optionnel) et `publisher.py`. Lit les `.mp4` montés dans `/data`. | Réseau interne Docker ; volume `./data:/data` |
| `mosquitto` | Broker **MQTT** assurant le découplage événementiel entre `vision-service` et `backend-api`. | `1883` (interne / hôte) |
| `backend-api` | API **FastAPI** structurée (`api/`, `services/`, `db/`) sans interface HTML personnalisée : expose Swagger `/docs`, l’authentification Admin (`R14`), les routes REST, `MQTTConsumerWorker` et `ResendNotifier`. | `8000:8000` |
| `postgres` | Base **PostgreSQL 16** persistante (`parkings`, `spots`, `observations`, `alert_rules`, `alert_events`, `admin_users`). | `5432:5432`, volume `pg_data` |
| `grafana` | **Grafana OSS** : unique interface de visualisation (compteurs live, état par place, historique et alertes) branchée en lecture seule sur PostgreSQL. | `3000:3000`, volume `grafana_data` |
| `mlflow` | Serveur **MLflow** Tracking & Registry démarré avec `--serve-artifacts --artifacts-destination /mlflow/artifacts` pour recevoir les poids `.pt` et matrices par HTTP (`mlflow-artifacts:/`). | `5001:5000`, volume `mlflow_data` |

### 7.2. Outils exécutés localement sur la machine hôte (`uv run`)

- **`models_training` (`build_dataset.py`, `train.py`, `evaluate.py`) :** s’exécute directement via `uv run python -m models_training…​` sur l’hôte pour générer `frames/`, les vignettes `empty/` / `not_empty/` et `manifest.json`, entraîner `ParkingCNN`, évaluer `YOLOPredictor` ou `CNNPredictor` et pousser les runs/modèles `@champion` vers [`http://localhost:5001`](http://localhost:5001).

- **`desktop_front_app/` & `vision_service.spot_helpers` :** application desktop externe CustomTkinter (`uv run --no-sync start:app` ou `uv run start:app`, écran login + sections `Draw Spots` & `Live Occupancy`, consommant uniquement `@champion` via `registry.py`) et utilitaire CLI headless (`uv run python -m vision_service.spot_helpers --load-mask …​`) exécutés localement sur la machine hôte. Lors de l’utilisation de `start:app`, seuls les 5 services Docker principaux (`docker compose up -d postgres mosquitto mlflow grafana backend-api`) doivent tourner afin que `vision-service` ne publie pas d’observations concurrentes sur MQTT ; le démarrage complet (`docker compose up -d`) reste dédié au mode headless sans interface desktop. Aucun code UI frontend n’est embarqué dans le conteneur `vision-service`.

|  |  |
|----|----|
|  | **Évolution future (V2) :** la documentation prévoit l’ajout optionnel ultérieur d’un profil `stream-simulator` (`MediaMTX` + `FFmpeg` ports `8554`/`8888`) et d’un workflow CI/CD `.github/workflows/ci-cd.yml` si le système est connecté à des caméras IP en direct. |

## 8. Concepts Transverses

Cette section rassemble le modèle de données, le cycle de vie Deep Learning/MLOps, la gestion des masques/stockage et les règles transverses.

### 8.1. Modèle de données relationnel (PostgreSQL)

Les données persistantes sont centralisées dans **PostgreSQL** (`infra/postgres/init.sql`) selon le schéma Entité-Relation ci-dessous :

![Schéma PostgreSQL](docs/images/8_1_er_diagram.png)

Figure 8. Schéma Entité-Relation PostgreSQL

| Table | Rôle et règles d’intégrité |
|----|----|
| `parkings` | Identifie le parking surveillé ainsi que le type (`mp4`) et l’URI de la source vidéo. |
| `spots` | Stocke les zones (`polygon_json`) issues d’un masque caméra avec contrainte d’unicité `UK_parking_spot(parking_id, spot_id)` (`R1`). |
| `observations` | Historise chaque état (`occupied`, `vacant`, `unknown`) avec `session_id`, `video_time_sec` (position dans la vidéo `.mp4`) et `processed_at` (horodatage réel de traitement) afin de distinguer une relecture d’une nouvelle analyse (`R6`). |
| `alert_rules` | Paramètre par parking `threshold_pct`, `hold_seconds`, `reactivation_pct`, `recipient_email` et `is_armed`. |
| `alert_events` | Journalise chaque alerte déclenchée (`channel = 'resend'`, taux constaté, statut, horodatage), affichable directement dans **Grafana**. |
| `admin_users` | Stocke les comptes administrateurs (`username` unique + `password_hash` `bcrypt`). |

### 8.2. Cycle de vie MLOps YOLO (`models_training` + MLflow)

1.  **Un masque par vue caméra (`TC1`) :** toutes les vidéos issues d’un même angle fixe (matin, nuit, pluie) partagent le même `mask.png` / `spots.json`. Un nouveau masque n’est créé (`desktop_front_app` `Draw Spots` ou `spot_helpers.py`) que pour une nouvelle caméra.

2.  **Évaluation sous `YOLOPredictor` :** `build_dataset.py` prépare `frames/`, vignettes (`empty/`, `not_empty/`) et `manifest.json` depuis une vidéo + masque ou `spots.json`, et `evaluate.py` mesure `YOLOPredictor` (`yolov8n.pt` / `yolov8n-obb.pt` + `IoU`) sur le même jeu de test.

3.  **Stockage MLflow & Promotion `@champion` (`R15`) :**

    - Les métriques (`Precision`, `Recall`, `F1-score`) et `confusion_matrix.png` sont envoyées au serveur MLflow.

    - Avec `--serve-artifacts --artifacts-destination /mlflow/artifacts`, les poids `.pt` sont archivés dans le volume Docker `mlflow_data` via HTTP (`mlflow-artifacts:/`), et le meilleur modèle atteignant `F1 ≥ 0,90` est promu **`@champion`** pour être consommé par `vision-service`.

4.  **Budget stockage local (`TC5`) :** les poids légers (`~6 Mo`) et vidéos `.mp4` (`data/videos/`) restent en local et sont exclus de Git via `.gitignore`.

### 8.3. Règles transverses d’occupation, d’alertes et de sécurité

- **Calcul d’occupation (`R3`, `R9`) :** taux = `100 × occupées / total` sur les places connues. Toute place marquée `unknown` n’est jamais comptée comme `vacant` et bloque les alertes globales dans `AlertEngine`.

- **Hystérésis des alertes (`R5`, `R11`) :** l’e-mail **Resend** n’est envoyé qu’une fois au dépassement de `threshold_pct` (maintenu `hold_seconds`), puis `is_armed` repasse à `false` jusqu’à ce que l’occupation redescende sous `reactivation_pct`.

- **Sécurité (`R14`) :** les endpoints d’administration (`PUT /api/spots`, `PUT /api/settings`) exigent un cookie JWT valide obtenu après vérification `bcrypt` sur `POST /auth/login`. Les secrets (`.env`) ne sont jamais commités.

## 9. Décisions d’Architecture (ADR)

Cette section justifie les choix techniques retenus face aux exigences `R1`–`R18` et aux contraintes de simplicité (`OC1`).

### 9.1. ADR-01 — Contrat unifié `SpotPredictor` (`YOLOPredictor` par défaut + `CNNPredictor` léger)

Problème  
Identifier l’état `occupied` / `vacant` de chaque place (`R2`, `R15` `F1 ≥ 0,90`) avec le minimum de code possible tout en permettant de comparer YOLO + IoU et un classifieur CNN léger sur le même jeu de test `manifest.json`.

Alternatives envisagées  
1.  Maintenir 3 lourds backbones CNN séparés (`SimpleParkingCNN`, `MobileNetV3`, `ResNet-18`) dans un module `ml_pipeline/` distinct.

2.  **Unifier `YOLOPredictor` (`YOLOv8 + ZoneIoUMatcher`, défaut production) et un unique `CNNPredictor` léger (`ParkingCNN` entraîné via `models_training/train.py`) derrière `SpotPredictor`.**

Décision  
Adopter **`YOLOPredictor`** par défaut et **`CNNPredictor`** en option légère sur vignettes (`empty/` vs `not_empty/`), tous deux évalués sur le même `manifest.json` dans `models_training/evaluate.py` (`--predictor yolo|cnn`) et promus `@champion` dans MLflow (`R15`).

### 9.2. ADR-02 — MLflow Tracking & Registry avec `--serve-artifacts`

Problème  
Comparer objectivement les configurations/poids YOLO (`R15`) et permettre au client local comme au conteneur `vision-service` d’archiver et télécharger les poids `.pt` sans erreur de système de fichiers (`R18`).

Décision  
Exécuter **MLflow** en conteneur Docker avec `--serve-artifacts --artifacts-destination /mlflow/artifacts` (transport HTTP `mlflow-artifacts:/`, volume persistant `mlflow_data`). Seul un modèle validé (`F1 ≥ 0,90`) obtient l’alias `@champion`.

### 9.3. ADR-03 — MQTT comme unique bus d’événements backend

Problème  
Découpler `vision-service` du stockage et des alertes (`R4`, `R12`) sans multiplier les protocoles temps réel (WebSockets, SSE, MJPEG) devenus inutiles sans interface front-end sur mesure (`OC1`).

Décision  
Conserver **MQTT** (`mosquitto`) comme unique bus asynchrone vers `backend/services/mqtt_worker.py`. Les protocoles **WebSocket**, **HTTP MJPEG** et **SSE** ne sont pas utilisés.

### 9.4. ADR-04 — PostgreSQL + Grafana comme unique tableau de bord utilisateur

Problème  
Offrir à la fois des compteurs temps réel, l’état par place, les courbes historiques filtrables (`R7`) et le journal des alertes sans développer ni maintenir d’application front-end HTML/JS.

Décision  
Stocker toutes les observations et alertes dans **PostgreSQL** et faire de **Grafana** (`localhost:3000`, rafraîchissement `5 s`) l’unique tableau de bord visuel du système.

### 9.5. ADR-05 — Backend FastAPI pur en 3 couches (`api/`, `services/`, `db/`) + Helpers `spot_helpers.py` & App Desktop externe

Problème  
Organiser proprement le code serveur tout en supprimant le code front-end HTML/JS (`frontend/`) et les états RAM (`live_state.py`), tout en gardant un moyen authentifié et simple de définir les polygones de places (`R1`).

Décision  
Structurer `backend/` en **`api/`** (routes REST + Swagger `/docs`), **`services/`** (`security`, `mqtt_worker`, `alerts`) et **`db/`** (SQLAlchemy/PostgreSQL). Fournir les helpers headless **`vision_service/spot_helpers.py`** (1 masque par caméra + import `mask.png`) consommés par l’application desktop externe **`desktop_front_app/`**.

### 9.6. ADR-06 — Resend + Journal PostgreSQL pour les alertes

Problème  
Prévenir immédiatement le gestionnaire par e-mail lors d’un épisode de saturation sans spam (`R5`, `R11`).

Décision  
Utiliser l’API **Resend** avec maintien temporaire (`hold_seconds`) et hystérésis (`reactivation_pct`), en journalisant chaque envoi dans `alert_events` (consultable dans Grafana).

### 9.7. ADR-07 — Vidéos `.mp4` enregistrées & conteneurisation Docker Compose (`uv`)

Problème  
Garantir une démonstration académique reproductible sans caméra IP physique ni simulateur GPU lourd (`TC2`, `R18`).

Décision  
Traiter des fichiers `.mp4` locaux (`./data/videos/`) avec export optionnel d’un `.mp4` annoté (vert/rouge) pour visualisation, gérer les dépendances uniquement via `pyproject.toml`/`uv.lock` et orchestrer les services via `docker-compose.yml`.

## 10. Exigences de Qualité

Cette section décline les exigences de qualité (`R15`–`R18`) et de sécurité/fiabilité en arbre de qualité et scénarios de test vérifiables (`OC3`).

### 10.1. Arbre de qualité

![Arbre de qualité](docs/images/10_1_quality_tree.png)

Figure 9. Arbre de qualité du système Smart Parking

### 10.2. Scénarios d’évaluation et critères d’acceptation

| Réf. | Attribut qualité | Scénario de test | Critère de validation attendu |
|----|----|----|----|
| `R15` | **Précision & Évaluation DL** | Préparer un manifeste annoté vérifié (`models_training/build_dataset.py`) et évaluer `YOLOPredictor` (`yolov8n-obb.pt` / `yolov8n.pt` + `IoU` via `models_training/evaluate.py`, `TC4`) dans **MLflow**. | **F1-score ≥ 0,90** sur `occupied` pour le modèle promu `@champion`, avec `Precision`, `Recall` et `confusion_matrix.png` archivés dans MLflow. |
| `R16` | **Réactivité de traitement** | Publier des observations extraites d’une séquence `.mp4` sur MQTT et mesurer la persistance en base PostgreSQL et l’évaluation d’alerte. | Enregistrement et évaluation d’alerte en **≤ 3 s** (95 % des cas) et visibilité dans **Grafana** au rafraîchissement (`5 s`). |
| `R11` | **Anti-spam d’alerte** | Faire passer l’occupation de `80 %` à `90 %`, maintenir `hold_seconds`, monter à `100 %`, puis descendre à `85 %` puis `< 80 %`. | **1 seul e-mail Resend** émis et journalisé dans `alert_events` ; aucune répétition avant passage sous `reactivation_pct`. |
| `R12`, `R17` | **Continuité & Reconnexion MQTT** | Redémarrer `mosquitto` pendant `15 s` durant une analyse `.mp4` puis vérifier la reprise des écritures PostgreSQL. | Reconnexion automatique `MQTTPublisher` / `MQTTConsumerWorker` sans crash ni fuite mémoire. |
| `R14` | **Sécurité des accès** | Appeler `PUT /api/spots` ou `PUT /api/settings` sans session Admin, puis après authentification sur `POST /auth/login`. | Accès anonyme refusé (`HTTP 401/403`) ; modification autorisée uniquement avec un cookie JWT valide. |
| `R18` | **Reproductibilité** | Installer les dépendances dans un environnement propre avec `uv sync`, lancer `uv run pytest` et démarrer `docker compose up -d`. | Tous les tests `pytest` passent (`100 %`) et tous les conteneurs (`postgres`, `mosquitto`, `mlflow`, `grafana`, `backend-api`, `vision-service`) démarrent sans étape manuelle cachée. |

## 11. Risques et Dette Technique

Le tableau suivant recense les principaux risques techniques identifiés et leurs mesures d’atténuation :

| Risque | Probabilité | Impact | Mitigation prévue |
|----|----|----|----|
| **Changement d’angle caméra ou de résolution** | Moyenne | Élevé | `1 masque par vue caméra` (`TC1`) : utiliser `desktop_front_app/` (`Draw Spots`) et `vision_service/spot_helpers.py` pour redimensionner/extraire ou redessiner les zones sur la 1ʳᵉ image. |
| **Conditions difficiles (nuit, pluie, ombres portées)** | Moyenne | Élevé | Échantillonner des vidéos variées (`TC4`), comparer `yolov8n-obb.pt` / `yolov8n.pt` et ajuster `--conf` / `--iou` / `overlap_mode` dans **MLflow** (`R15`). |
| **Auto-évaluation biaisée des labels brouillons** | Moyenne | Élevé | Inspecter visuellement les images `review_*.jpg` générées par `models_training/build_dataset.py --prelabel` avant de valider `manifest.json` comme vérité terrain (`TC4`). |
| **Charge CPU élevée sans GPU lors de l’inférence** | Élevée | Moyen | Utiliser des poids légers (`yolov8n-obb.pt` / `yolov8n.pt`) et ajuster `frame_step` (ex. `15`) ou la cadence de prédiction. |
| **Croissance du stockage local (vidéos & MLflow)** | Faible | Moyen | Exclure `data/`, `data_/`, `*.pt` et `mlartifacts/` de Git (`.gitignore`), échantillonner les frames en `.jpg` espacés (`2–5 s`) et limiter la taille des vidéos de démo (`~0,5–2 Go` au total). |
| **Indisponibilité temporaire de Resend ou Mosquitto** | Faible | Moyen | Journaliser le statut (`sent`/`dry_run`/`failed`) dans `alert_events` (visible dans Grafana) et activer la reconnexion automatique MQTT (`R12`). |

## 12. Glossaire

| Terme | Synonyme / Sigle | Définition dans le projet |
|----|----|----|
| **Spot** | Place (`spot_id`) | Zone polygonale définie sur l’image d’une caméra représentant une place de parking unique (`R1`). |
| **Masque caméra** | `mask.png` / `spots.json` | Carte binaire (zones blanches sur fond noir) ou JSON listant les polygones d’une vue caméra (`1 masque par caméra`, partagé entre toutes ses vidéos). |
| **`SpotPredictor`** | Interface prédictive | Contrat Python partagé (`predict(frame, spots)`) implémenté par `YOLOPredictor` pour évaluer et déployer de façon uniforme le modèle `@champion`. |
| **YOLO** | *You Only Look Once* | Réseau de détection d’objets temps réel localisant les véhicules (`car`, `truck`, `bus`, `motorcycle`, OBB aerial), couplé à l’IoU (`YOLOPredictor`). |
| **IoU** | *Intersection over Union* | Ratio aire d’intersection / aire d’union mesurant le chevauchement entre une boîte véhicule YOLO et le polygone d’une place. |
| **F1-score** | — | Moyenne harmonique de `Precision` et `Recall`, cible `≥ 0,90` sur la classe `occupied` (`R15`). |
| **Hystérésis** | Seuil de réactivation | Mécanisme séparant le seuil de déclenchement (ex. `90 %`) du seuil de réarmement (ex. `< 80 %`) pour éviter les e-mails répétés (`R11`). |
| **MQTT** | *MQ Telemetry Transport* | Bus de messagerie léger *publish/subscribe* (`mosquitto`) reliant `vision-service` et `backend/services/mqtt_worker.py`. |
| **MLflow** | Tracking & Registry | Serveur MLOps centralisant courbes d’entraînement, matrices de confusion et modèles versionnés (`@champion`, `--serve-artifacts`). |
| **Grafana** | Tableau de bord unique | Outil de visualisation lisant PostgreSQL pour afficher l’état direct des places, les compteurs, l’historique (`R7`) et le journal des alertes. |
| **Resend** | — | API HTTPS utilisée pour envoyer les e-mails d’alerte de saturation au gestionnaire (`R5`, `R11`). |

## 13. Ressources

| Sujet | Description | Lien |
|----|----|----|
| **IoU (Intersection over Union)** | Explication visuelle du calcul de recouvrement entre deux boîtes englobantes (utilisé pour associer les véhicules détectés par YOLO aux zones de places). | [Vidéo YouTube — IoU](https://youtu.be/RgQbweTwrkU?si=v-k-uAZ0qvlS3zsy) |

Last updated 2026-12-12 12:12:27 UTC
