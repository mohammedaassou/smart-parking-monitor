<div id="toc" class="toc">

<div id="toctitle">

Table des matières

</div>

- [1. Introduction et objectifs](#section-introduction-and-goals)
  - [1.1. Vue d’ensemble des exigences](#_vue_densemble_des_exigences)
  - [1.2. Objectifs de qualité](#_objectifs_de_qualité)
  - [1.3. Parties prenantes](#_parties_prenantes)
- [2. Contraintes d’architecture](#section-architecture-constraints)
  - [2.1. Contraintes techniques](#_contraintes_techniques)
  - [2.2. Contraintes organisationnelles](#_contraintes_organisationnelles)
  - [2.3. Conventions](#_conventions)
- [3. Contexte et périmètre](#section-context-and-scope)
  - [3.1. Contexte métier](#_contexte_métier)
  - [3.2. Contexte technique](#_contexte_technique)
- [4. Stratégie de solution](#section-solution-strategy)
  - [4.1. 1. Contrat unifié `SpotPredictor` (`YOLOPredictor` et `CNNPredictor`)](#_1_contrat_unifié_spotpredictor_yolopredictor_et_cnnpredictor)
  - [4.2. 2. Boucle MLOps complète avec MLflow (`R15`)](#_2_boucle_mlops_complète_avec_mlflow_r15)
  - [4.3. 3. Découplage MQTT et Backend en 3 couches (`api/`, `services/`, `db/`)](#_3_découplage_mqtt_et_backend_en_3_couches_api_services_db)
  - [4.4. 4. Grafana comme unique tableau de bord (`R3`, `R7`)](#_4_grafana_comme_unique_tableau_de_bord_r3_r7)
  - [4.5. Alignement entre stratégie et exigences](#_alignement_entre_stratégie_et_exigences)
- [5. Vue des blocs de construction](#section-building-block-view)
  - [5.1. Niveau 1 : Vue générale de `smart-parking`](#_niveau_1_vue_générale_de_smart_parking)
  - [5.2. Niveau 2 : Structure exacte du code (`models_training`, `vision_service`, `desktop_front_app`, `backend`)](#_niveau_2_structure_exacte_du_code_models_training_vision_service_desktop_front_app_backend)
    - [5.2.1. 1. `models_training/` : Évaluation et entraînement hors-ligne](#_1_models_training_évaluation_et_entraînement_hors_ligne)
    - [5.2.2. 2. `vision_service/` : Moteur d’inférence vidéo](#_2_vision_service_moteur_dinférence_vidéo)
    - [5.2.3. 3. `backend/` : API REST en 3 couches (`api/`, `services/`, `db/`)](#_3_backend_api_rest_en_3_couches_api_services_db)
    - [5.2.4. 4. `desktop_front_app/` : Client desktop CustomTkinter](#_4_desktop_front_app_client_desktop_customtkinter)
- [6. Vue d’exécution](#section-runtime-view)
  - [6.1. Scénario 1 : Évaluation Deep Learning hors-ligne (`models_training` vers MLflow)](#_scénario_1_évaluation_deep_learning_hors_ligne_models_training_vers_mlflow)
  - [6.2. Scénario 2 : Exécution nominale sur vidéo enregistrée, alerte et Grafana](#_scénario_2_exécution_nominale_sur_vidéo_enregistrée_alerte_et_grafana)
  - [6.3. Extension future (V2) : Perte de flux vidéo en direct (`R8` à `R10`, `R12`)](#_extension_future_v2_perte_de_flux_vidéo_en_direct_r8_à_r10_r12)
- [7. Vue de déploiement](#section-deployment-view)
  - [7.1. Services Docker Compose](#_services_docker_compose)
  - [7.2. Outils lancés en local sur la machine hôte (`uv run`)](#_outils_lancés_en_local_sur_la_machine_hôte_uv_run)
- [8. Concepts transverses](#section-crosscutting-concepts)
  - [8.1. Modèle de données relationnel (PostgreSQL)](#_modèle_de_données_relationnel_postgresql)
  - [8.2. Cycle de vie des modèles (`models_training` et MLflow)](#_cycle_de_vie_des_modèles_models_training_et_mlflow)
  - [8.3. Règles communes de calcul, d’alertes et de sécurité](#_règles_communes_de_calcul_dalertes_et_de_sécurité)
- [9. Décisions d’architecture (ADR)](#section-architecture-decisions)
  - [9.1. ADR-01 : Contrat unifié `SpotPredictor` (`YOLOPredictor` par défaut et `CNNPredictor` léger)](#_adr_01_contrat_unifié_spotpredictor_yolopredictor_par_défaut_et_cnnpredictor_léger)
  - [9.2. ADR-02 : MLflow Tracking et Registry avec `--serve-artifacts`](#_adr_02_mlflow_tracking_et_registry_avec_serve_artifacts)
  - [9.3. ADR-03 : MQTT comme unique bus d’événements backend](#_adr_03_mqtt_comme_unique_bus_dévénements_backend)
  - [9.4. ADR-04 : PostgreSQL et Grafana comme unique tableau de bord](#_adr_04_postgresql_et_grafana_comme_unique_tableau_de_bord)
  - [9.5. ADR-05 : Backend FastAPI en 3 couches (`api/`, `services/`, `db/`), helpers `spot_helpers.py` et client CustomTkinter](#_adr_05_backend_fastapi_en_3_couches_api_services_db_helpers_spot_helpers_py_et_client_customtkinter)
  - [9.6. ADR-06 : Resend et journal PostgreSQL pour les alertes](#_adr_06_resend_et_journal_postgresql_pour_les_alertes)
  - [9.7. ADR-07 : Vidéos `.mp4` enregistrées et Docker Compose avec `uv`](#_adr_07_vidéos_mp4_enregistrées_et_docker_compose_avec_uv)
- [10. Exigences de qualité](#section-quality-requirements)
  - [10.1. Arbre de qualité](#_arbre_de_qualité)
  - [10.2. Scénarios d’évaluation et critères de validation](#_scénarios_dévaluation_et_critères_de_validation)
- [11. Risques et dette technique](#section-risks-and-technical-debt)
- [12. Glossaire](#section-glossary)
- [13. Ressources](#section-resources)

</div>

<div class="sect1">

## 1. Introduction et objectifs

<div class="sectionbody">

<div class="paragraph">

Le projet Smart Parking Occupancy Detection & Alert System détecte automatiquement si les places d’un parking sont libres ou occupées à partir de vidéos `.mp4`. Il met à jour les tableaux de bord Grafana, envoie un e-mail via Resend quand le parking est presque plein et garde l’historique dans PostgreSQL.

</div>

<div class="sect2">

### 1.1. Vue d’ensemble des exigences

<div class="paragraph">

Les exigences portent les identifiants `R1` à `R18`. La version V1 couvre le système complet sur vidéos enregistrées, et la version V2 rassemble les futures évolutions pour caméras en direct.

</div>

<div class="ulist">

- V1, système livré (`R1` à `R7`, `R14` à `R18`) :

- Création des zones de places (1 masque par vue caméra) via `desktop_front_app` (`Draw Spots`), `vision_service/spot_helpers.py` ou un fichier `mask.png` / `spots.json`, puis analyse de vidéos `.mp4`.

- Évaluation Deep Learning hors-ligne dans `models_training/` (`build_dataset.py`, `train.py`, `evaluate.py`) avec MLflow pour comparer `YOLOPredictor` (`yolov8n-obb.pt` en vue aérienne, `yolov8n.pt` en vue caméra inclinée) et `CNNPredictor` (`ParkingCNN`) sous le contrat `SpotPredictor`, avant de promouvoir le modèle `@champion` (`F1 >= 0,90`).

- Backend léger sans site web HTML/JS maison : API REST FastAPI (`api/`, `services/`, `db/`), bus MQTT Mosquitto, base PostgreSQL, alertes e-mail Resend, tableaux de bord Grafana et export vidéo `.mp4` annoté en vert et rouge.

- V2, évolutions futures optionnelles (`R8` à `R13`) : ajout de caméras IP/RTSP en direct, détection de coupure de flux de plus de `10 s` (`unknown`), confirmation sur plusieurs images (`R10`), reconnexion vidéo et moyennes pondérées. Le délai de maintien (`hold_seconds`) et l’hystérésis (`R11`) fonctionnent déjà dans `AlertEngine`.

</div>

| ID | Exigence | Version | Critère d’acceptation |
|----|----|----|----|
| R1 | Définir et enregistrer les zones de places (1 masque par caméra via `Draw Spots` dans `desktop_front_app/`, `spot_helpers.py` ou l’API) avec un `spot_id` unique. | V1 (Must) | Les zones restent présentes après redémarrage et tout `spot_id` en double est refusé (`HTTP 400`). |
| R2 | Analyser une vidéo `.mp4` à angle fixe et classer chaque place comme `occupied` ou `vacant` avec le contrat `SpotPredictor` (`@champion`) et un horodatage. | V1 (Must) | Chaque observation contient `spot_id`, `state` (`occupied` ou `vacant`) et `observed_at`. |
| R3 | Afficher dans Grafana les places libres, les places occupées et le taux d’occupation (`100 × occupées / total`), avec export `.mp4` annoté en vert et rouge. | V1 (Must) | Pour 8 places occupées sur 10, Grafana affiche 8 occupées, 2 libres et 80 %, et la vidéo exportée trace les cadres verts et rouges. |
| R4 | Envoyer chaque observation sur MQTT sans changer ses champs (`spot_id`, `state`, `observed_at`) vers la base et le moteur d’alerte. | V1 (Must) | Chaque message MQTT reçu est enregistré dans PostgreSQL et vérifié pour les alertes tel quel. |
| R5 | Régler un seuil d’occupation et envoyer un seul e-mail via Resend (journalisé dans `alert_events`) quand ce seuil est dépassé. | V1 (Must) | Avec un seuil à 90 %, passer de 80 % à 90 % envoie 1 e-mail et crée 1 ligne en base ; rester à 90 % ne renvoie pas d’e-mail. |
| R6 | Enregistrer l’historique en base en séparant le parking, la session, le temps dans la vidéo (`video_time_sec`) et l’heure de traitement (`processed_at`). | V1 (Must) | Les données survivent au redémarrage, et rejouer une vidéo ne mélange pas l’ancien et le nouveau passage. |
| R7 | Afficher l’évolution de l’occupation et l’historique des alertes sur une période choisie dans Grafana ou via `GET /api/history`. | V1 (Must) | Seules les données de la période demandée apparaissent ; une période invalide renvoie `HTTP 400`. |
| R8 | Lire un flux vidéo en direct depuis un serveur RTSP/HTTP ou une caméra IP fixe. | V2 (Future) | Une entrée puis une sortie sur le flux apparaissent dans Grafana. |
| R9 | Signaler une perte de flux de plus de `10 s`, passer les places à `unknown` (jamais comptées comme libres) et bloquer les alertes globales. | V2 (Future / Sûreté active) | Si une place vaut `unknown`, le taux global devient indisponible et aucun e-mail Resend ne part. |
| R10 | Confirmer un changement d’état après `N` images concordantes de suite. | V2 (Future) | Avec `N = 3`, une erreur isolée sur 1 image ne change pas l’état de la place. |
| R11 | Vérifier une durée de maintien (`hold_seconds`) au-dessus du seuil et un seuil de retour (`reactivation_pct`) pour réactiver l’alerte. | V1 / V2 (Must) | Avec un seuil à 90 % pendant `10 s` et un retour sous 80 %, un seul e-mail part par épisode. |
| R12 | Reconnecter automatiquement le système après une coupure du broker MQTT, de la base ou du flux vidéo. | V1 (MQTT) / V2 (Flux) | Après un arrêt de `mosquitto`, la connexion reprend toute seule et les envois continuent. |
| R13 | Calculer dans Grafana l’occupation moyenne pondérée par la durée, par heure et par jour, sans les périodes `unknown`. | V2 (Future) | Les moyennes horaires et journalières correspondent au calcul pondéré attendu. |
| R14 | Limiter la modification des places, de la source vidéo et des seuils aux administrateurs connectés (`username` et `password`). | V1 (Must) | Un appel anonyme à `PUT /api/spots` ou `PUT /api/settings` renvoie `HTTP 401` ou `403`. |

Tableau 1. Exigences fonctionnelles et règles métier (`R1` à `R14`) {.tableblock .frame-all .grid-all .stretch}

<div class="admonitionblock important">

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<tbody>
<tr>
<td class="icon"><em></em></td>
<td class="content"><div class="paragraph">
<p>Hors périmètre : la réservation de places, le paiement, la lecture automatique des plaques d’immatriculation et la création d’un site web HTML/JS personnalisé (remplacé par Grafana et Swagger <code>/docs</code>) ne font pas partie de ce projet.</p>
</div></td>
</tr>
</tbody>
</table>

</div>

</div>

<div class="sect2">

### 1.2. Objectifs de qualité

<div class="paragraph">

Les critères suivants (`R15` à `R18`) guident les choix techniques et servent de tests de validation :

</div>

| ID | Objectif qualité | Motivation et critère mesurable | Version |
|----|----|----|----|
| R15 | Précision et évaluation DL | Comparer `YOLOPredictor` (`yolov8n-obb.pt` ou `yolov8n.pt` + IoU) et `CNNPredictor` (`ParkingCNN`) via `models_training/evaluate.py` sur un jeu de test vérifié (`build_dataset.py`) dans MLflow. Le modèle `@champion` vise un `F1-score >= 0,90` sur `occupied`, avec Precision, Recall et matrice de confusion enregistrés. | V1 |
| R16 | Réactivité | Une observation issue d’une image `.mp4` doit être enregistrée en base et évaluée pour les alertes en `3 s` maximum (95 % des cas), puis visible dans Grafana (rafraîchi toutes les `5 s`). | V1 |
| R17 | Stabilité | Lire toutes les vidéos `.mp4` de démonstration du début à la fin sans fuite mémoire ni arrêt des conteneurs. | V1 |
| R18 | Reproductibilité | Installer et lancer le projet sur macOS, Windows ou Linux avec `uv` (`pyproject.toml` / `uv.lock`) et Docker Compose. | V1 |

</div>

<div class="sect2">

### 1.3. Parties prenantes

| Rôle | Besoins et attentes | Interface principale |
|----|----|----|
| Conducteur / Opérateur | Voir rapidement le nombre de places libres, l’état de chaque place et le taux d’occupation. | Tableaux de bord Grafana (`localhost:3000`) |
| Gestionnaire de parking | Suivre l’occupation, analyser les périodes chargées (`R7`), consulter l’historique et recevoir les e-mails d’alerte (`R5`, `R11`). | Grafana et e-mails Resend |
| Administrateur | Se connecter (`R14`), dessiner le masque caméra dans `desktop_front_app/` (`Draw Spots`), importer les zones (`R1`), choisir la vidéo `.mp4` et régler les seuils. | Application `desktop_front_app/` (`start:app`) et FastAPI Swagger UI (`localhost:8000/docs`) |
| Professeur / Évaluateur (Deep Learning) | Vérifier la préparation des données (`build_dataset.py`), l’entraînement (`train.py`), l’évaluation (`YOLOPredictor` / `CNNPredictor`), les métriques MLflow (`@champion`) et la démonstration vidéo. | MLflow UI (`localhost:5001`), Grafana, `start:app`, `.mp4` annoté et documentation |

</div>

</div>

</div>

<div class="sect1">

## 2. Contraintes d’architecture

<div class="sectionbody">

<div class="paragraph">

Cette section liste les règles techniques, les choix de méthode et les conventions suivis dans tout le projet.

</div>

<div class="sect2">

### 2.1. Contraintes techniques

| ID | Contrainte | Contexte et justification |
|----|----|----|
| TC1 | Caméra à angle fixe (1 masque par vue) | Les zones des places (`spots`) utilisent des coordonnées en pixels sur une caméra fixe (`mask.png` ou `spots.json`). Plusieurs vidéos prises sous le même angle (matin, nuit, pluie) réutilisent le même masque. On crée un nouveau masque seulement si l’angle de la caméra change (`R1`). |
| TC2 | Exécution locale sur vidéos `.mp4` | Le projet fonctionne sans caméra IP réelle ni simulateur 3D lourd (comme CARLA) en lisant des fichiers `.mp4` dans `data/videos/`. |
| TC3 | Écosystème Python unifié (`uv`) | L’évaluation hors-ligne (`models_training`), la vision (`vision_service` : OpenCV, Ultralytics YOLO, PyTorch, Shapely), l’application desktop (`desktop_front_app` : CustomTkinter) et le backend (`FastAPI`, SQLAlchemy) partagent un seul `pyproject.toml` et `uv.lock` (`R18`). |
| TC4 | Jeu de test vérifié et indépendant | Les manifestes générés par `models_training/build_dataset.py` (`R15`) sont contrôlés visuellement (`review_*.jpg`) et proviennent de séquences séparées des réglages initiaux pour éviter d’évaluer le modèle sur ses propres brouillons. |
| TC5 | Contrôle du stockage local (hors Git) | Les vidéos `.mp4`, vignettes (`empty/`, `not_empty/`), poids `.pt` et artefacts MLflow sont ignorés par Git (`.gitignore`) et restent sur la machine locale (images `.jpg` espacées et volume Docker `mlflow_data`). |
| TC6 | Sécurité des routes d’administration (`R14`) | Toute route qui modifie les places, la vidéo active ou les seuils demande une session admin (`username` et `password`) vérifiée côté serveur. |

</div>

<div class="sect2">

### 2.2. Contraintes organisationnelles

| ID | Contrainte | Contexte et justification |
|----|----|----|
| OC1 | Simplicité et maintenance facile | Il n’y a pas d’interface web HTML/JS maison ni de flux temps réel complexe (WebSocket, MJPEG ou SSE). Grafana et Swagger `/docs` couvrent la visualisation et la configuration. |
| OC2 | Rôle clair pour chaque outil | Chaque brique (PyTorch/YOLO, scikit-learn, Shapely, MLflow, FastAPI, MQTT, PostgreSQL, Grafana, Resend) répond à un besoin précis. |
| OC3 | Synchronisation documentation et code | Après un changement de structure, de module ou de décision (ADR), l’équipe met à jour `docs/src/` et les schémas `docs/images/`, compile via `./docs/build.sh` et vérifie `uv run pytest`. |

</div>

<div class="sect2">

### 2.3. Conventions

| ID | Convention | Détail |
|----|----|----|
| C1 | Documentation structurée | Documentation en français simple rédigée en AsciiDoc (`.adoc`), accompagnée de schémas Draw.io et compilée en HTML et PDF. |
| C2 | Notation unique des exigences | Les identifiants `R1` à `R18` servent de repères communs entre les documents et les tests `pytest`. |
| C3 | Contrat modèle et états normalisés | Tout prédicteur conforme à `SpotPredictor` (`YOLOPredictor` ou `CNNPredictor`) renvoie `{spot_id, state, confidence}` avec `state` égal à `occupied` ou `vacant` (`unknown` sert uniquement quand aucun état valide n’est disponible). |

</div>

</div>

</div>

<div class="sect1">

## 3. Contexte et périmètre

<div class="sectionbody">

<div class="paragraph">

Cette section montre comment le système fonctionne avec ses utilisateurs, les vidéos locales, le pipeline Deep Learning et les services externes.

</div>

<div class="sect2">

### 3.1. Contexte métier

<div class="imageblock">

<div class="content">

<img src="docs/images/03_business_context.png" style="width:100.0%" alt="Contexte métier" />

</div>

<div class="title">

Figure 1. Contexte métier du système Smart Parking

</div>

</div>

<div class="ulist">

- Fichiers vidéo `.mp4` et masque caméra : fournissent les séquences enregistrées du parking (1 masque par vue caméra, préparé via `desktop_front_app/` et `spot_helpers.py`).

- Administrateur : se connecte dans `desktop_front_app/` (`POST /auth/login`), dessine les places dans `Draw Spots` (enregistrées via `PUT /api/spots`), choisit la vidéo active et règle les seuils d’alerte (`R1`, `R14`).

- Conducteur / Gestionnaire : consulte les places libres, les places occupées, le taux `%`, l’historique par période (`R7`) et le journal des alertes dans Grafana (`localhost:3000`).

- Professeur / Évaluateur : vérifie les métriques (`Precision`, `Recall`, `F1-score`) et les matrices de confusion de `YOLOPredictor` et `CNNPredictor` dans MLflow (`localhost:5001`), ainsi que la vidéo `.mp4` annotée.

- Resend (service e-mail externe) : reçoit les requêtes du backend pour envoyer un e-mail au gestionnaire quand le parking atteint le seuil configuré (`R5`, `R11`).

</div>

</div>

<div class="sect2">

### 3.2. Contexte technique

<div class="imageblock">

<div class="content">

<img src="docs/images/03_technical_context.png" style="width:100.0%" alt="Contexte technique" />

</div>

<div class="title">

Figure 2. Contexte technique et protocoles d’échange

</div>

</div>

| Interface | Émetteur vers Récepteur | Protocole / Format | Rôle et contenu échangé |
|----|----|----|----|
| Données et évaluation | Vidéos `.mp4` / `mask.png` vers `models_training` puis `mlflow` | Python et HTTP (`mlflow-artifacts:/`) | Extraction d’images de test et vignettes (`empty/`, `not_empty/`), entraînement `ParkingCNN`, benchmark `YOLOPredictor` ou `CNNPredictor` et promotion `@champion` (`R15`). |
| Lecture vidéo | Fichiers `.mp4` (`./data`) vers `vision-service` | OpenCV (`cv2.VideoCapture`) | Lecture image par image de la vidéo enregistrée et export optionnel d’un `.mp4` annoté en vert et rouge. |
| Administration API | Admin vers et depuis `backend` (FastAPI) | HTTP/HTTPS REST + Cookie JWT (Swagger `/docs`) | Connexion `username` / `password` (`R14`), gestion des zones `spots` (`R1`), source vidéo et seuils d’alerte (`R5`, `R11`). |
| Bus d’événements | `vision-service` vers `mosquitto` puis `backend` | MQTT (JSON, QoS 1) | Envoi des observations `{spot_id, state, confidence, video_time_sec, observed_at, session_id}` sans modifier les champs (`R4`). |
| Stockage et tableaux de bord | `backend` avec PostgreSQL, lu par Grafana | SQL (TCP) | Sauvegarde des parkings, places, règles d’alerte, comptes Admin et observations (`R6`), puis requêtes lecture seule Grafana (`R3`, `R7`). |
| Notification e-mail | `backend` (`AlertEngine`) vers API Resend | REST HTTPS (JSON + clé API) | Envoi d’e-mails d’alerte quand la capacité est atteinte avec hystérésis (`R5`, `R11`). |

</div>

</div>

</div>

<div class="sect1">

## 4. Stratégie de solution

<div class="sectionbody">

<div class="paragraph">

L’architecture reste simple à lire et à maintenir grâce à quatre choix techniques principaux.

</div>

<div class="sect2">

### 4.1. 1. Contrat unifié `SpotPredictor` (`YOLOPredictor` et `CNNPredictor`)

<div class="paragraph">

Tous les modèles respectent une seule signature de prédiction :

</div>

<div class="listingblock">

<div class="content">

```highlight
predict(frame, spots) -> [{spot_id, state ("occupied" | "vacant"), confidence}]
```

</div>

</div>

<div class="ulist">

- `YOLOPredictor` (défaut production, `ADR-01`) : détecte les véhicules sur l’image complète (`yolov8n-obb.pt` en vue aérienne ou `yolov8n.pt` en vue inclinée) et utilise un index spatial `shapely.STRtree` pour calculer le chevauchement IoU ([Ressources](#section-resources)) avec chaque zone (`R2`). Quand les places changent, aucun réentraînement n’est nécessaire.

- `CNNPredictor` (`ParkingCNN`, option légère sur vignettes) : découpe chaque place avec `crop_spot_bgr` et classe la vignette (`empty` ou `not_empty`) en un seul lot PyTorch. Ce mode est utile pour des angles verticaux serrés ou pour comparer deux approches sous `SpotPredictor`.

</div>

</div>

<div class="sect2">

### 4.2. 2. Boucle MLOps complète avec MLflow (`R15`)

<div class="ulist">

- Le package hors-ligne `models_training/` crée les images, les vignettes (`empty/` et `not_empty/`) et le fichier `manifest.json` (`build_dataset.py`), entraîne `ParkingCNN` (`train.py` avec `train_test_split` et `accuracy_score` de `scikit-learn`) et évalue `YOLOPredictor` ou `CNNPredictor` sur le même `manifest.json` (`evaluate.py`).

- Le meilleur modèle atteignant `F1 >= 0,90` reçoit l’alias `@champion` dans le registre `parking-models` de MLflow (avec `--serve-artifacts` dans le volume Docker `mlflow_data`).

- Au démarrage, `vision_service/registry.py` télécharge `@champion` et charge automatiquement `YOLOPredictor` ou `CNNPredictor` selon le tag MLflow du run.

</div>

</div>

<div class="sect2">

### 4.3. 3. Découplage MQTT et Backend en 3 couches (`api/`, `services/`, `db/`)

<div class="ulist">

- `vision-service` lit la vidéo `.mp4`, prédit l’état de chaque place avec `@champion`, exporte si besoin un `.mp4` annoté et publie les observations sur MQTT (`mosquitto`, `R4`).

- `backend` sépare clairement les rôles sans code HTML/JS :

- `api/` : routes REST (`auth`, `config`, `live`) documentées dans Swagger `/docs` et protégées par JWT (`R14`).

- `services/` : worker MQTT (`mqtt_worker.py`), sécurité `bcrypt`/JWT (`security.py`) et moteur d’alertes Resend avec hystérésis (`alerts.py`, `R5`, `R11`).

- `db/` : modèles SQLAlchemy et requêtes PostgreSQL (`repository.py`, `R1`, `R6`).

</div>

</div>

<div class="sect2">

### 4.4. 4. Grafana comme unique tableau de bord (`R3`, `R7`)

<div class="paragraph">

Au lieu d’écrire une interface web complète (WebSockets, SSE ou MJPEG), Grafana lit directement PostgreSQL toutes les `5 s` et affiche :

</div>

<div class="ulist">

- Le taux d’occupation actuel, le nombre de places libres et occupées, et l’état par place (`P-01`, `P-02`, …​).

- Les courbes d’historique filtrées par date (`R7`) et le journal des alertes e-mail (`alert_events`).

</div>

</div>

<div class="sect2">

### 4.5. Alignement entre stratégie et exigences

| Objectif | Choix technique principal |
|----|----|
| Précision et comparaison DL (`R15`) | `YOLOPredictor` (YOLO + `STRtree` IoU) et `CNNPredictor` (`ParkingCNN`) évalués sur le même `manifest.json` avec suivi MLflow (`@champion`). |
| Interface simple (`R1`, `R3`, `R7`) | Client desktop `desktop_front_app/` (`Draw Spots` et vue live `1x`), Swagger `/docs` pour l’admin, Grafana comme tableau de bord unique et `.mp4` annoté. |
| Alertes fiables (`R5`, `R11`) | `AlertEngine` avec `threshold_pct`, `hold_seconds`, `reactivation_pct` et envoi via Resend. |
| Reproductibilité (`R18`) | Dépendances gérées uniquement avec `pyproject.toml` et `uv.lock`, et services lancés par `docker-compose.yml`. |

</div>

</div>

</div>

<div class="sect1">

## 5. Vue des blocs de construction

<div class="sectionbody">

<div class="paragraph">

Cette section présente la structure du code et fait le lien direct entre chaque bloc du schéma et les dossiers réels du dépôt (`models_training/`, `vision_service/`, `desktop_front_app/`, `backend/`).

</div>

<div class="sect2">

### 5.1. Niveau 1 : Vue générale de `smart-parking`

<div class="paragraph">

Le projet sépare l’évaluation hors-ligne (`models_training` avec `mlflow-server`), la chaîne d’exécution Docker (`vision-service`, `mqtt-broker`, `backend-api`, `postgresql-db`, `grafana-analytics`) et l’application locale `desktop_front_app/`.

</div>

<div class="imageblock">

<div class="content">

<img src="docs/images/5_1_level1_architecture.png" style="width:100.0%" alt="Niveau 1 smart-parking" />

</div>

<div class="title">

Figure 3. Niveau 1 : Blocs principaux de smart-parking

</div>

</div>

| Bloc | Rôle | Exigences |
|----|----|----|
| `models_training/` | Chaîne hors-ligne : crée `frames/`, vignettes (`empty/`, `not_empty/`) et `manifest.json` (`build_dataset.py`), entraîne `ParkingCNN` (`train.py`) et compare `YOLOPredictor` ou `CNNPredictor` sur un jeu de test fixe pour promouvoir `@champion` dans MLflow (`F1 >= 0,90`). | `R15` |
| `mlflow-server` (`infra/mlflow/`) | Serveur MLflow Tracking et Model Registry (`--serve-artifacts`) qui garde les métriques, les matrices de confusion et les fichiers `.pt` dans le volume `mlflow_data`. | `R15`, `R18` |
| `vision-service` (`vision_service/`) | Service vidéo sans écran : lit la vidéo `.mp4`, charge `@champion` (`YOLOPredictor` avec `STRtree` IoU ou `CNNPredictor`), exporte optionnellement un `.mp4` annoté, envoie les observations sur MQTT et fournit les helpers de masques (`spot_helpers.py`). | `R1` à `R4`, `R16`, `R17` |
| `desktop_front_app/` | Application locale CustomTkinter (`uv run start:app`) pour se connecter, dessiner ou importer les places, et lancer la détection live à vitesse `1x` en réutilisant `vision_service/`. | `R1` à `R4`, `R14` |
| `mqtt-broker` (`mosquitto`) | Broker Eclipse Mosquitto qui transporte les messages JSON entre `vision-service` (ou `start:app`) et `backend-api` sans les bloquer. | `R4`, `R12` |
| `backend-api` (`backend/`) | API FastAPI en trois couches (`api/`, `services/`, `db/`) : connexion Admin (`R14`), routes REST des places et seuils, consommation MQTT, enregistrement PostgreSQL et e-mails Resend. | `R1`, `R4` à `R7`, `R11`, `R14` |
| `postgresql-db` (`postgres`) | Base relationnelle pour les parkings, places (`spot_id`), observations (`video_time_sec` et `processed_at`), règles et journaux d’alertes, et comptes Admin. | `R1`, `R6` |
| `grafana-analytics` (`grafana`) | Unique tableau de bord utilisateur (lecture seule sur PostgreSQL toutes les `5 s`) : taux d’occupation, places libres et occupées, détail par place, historique par période et alertes. | `R3`, `R7` |

Tableau 2. Blocs contenus (Niveau 1) {.tableblock .frame-all .grid-all .stretch}

</div>

<div class="sect2">

### 5.2. Niveau 2 : Structure exacte du code (`models_training`, `vision_service`, `desktop_front_app`, `backend`)

<div class="paragraph">

Chaque package regroupe des modules courts avec un rôle précis.

</div>

<div class="imageblock">

<div class="content">

<img src="docs/images/5_2_level2_modules.png" style="width:100.0%" alt="Niveau 2 modules internes" />

</div>

<div class="title">

Figure 4. Niveau 2 : Modules internes et structure du code

</div>

</div>

<div class="sect3">

#### 5.2.1. 1. `models_training/` : Évaluation et entraînement hors-ligne

| Module | Rôle | Entrées / Sorties |
|----|----|----|
| `build_dataset.py` | Échantillonne une vidéo `.mp4` via `np.linspace` avec `mask.png` ou `spots.json` (`read_spots_json`) pour créer `frames/`, les vignettes (`empty/`, `not_empty/`) et `manifest.json`. | Entrée : `.mp4` + masque ou JSON. Sortie : `frames/`, `empty/`, `not_empty/`, `manifest.json` |
| `train.py` | Entraîne `ParkingCNN` sur `empty/` et `not_empty/` avec séparation stratifiée `train_test_split` et `accuracy_score` de `scikit-learn`, puis sauve le meilleur fichier `.pt`. | Entrée : `empty/` + `not_empty/`. Sortie : `parking_cnn_best.pt` |
| `evaluate.py` | Teste `YOLOPredictor` ou `CNNPredictor` (`--predictor yolo|cnn`) sur `manifest.json` avec `scikit-learn` (`Precision`, `Recall`, `F1-score`, matrice de confusion) et promeut `@champion` si `F1 >= 0,90` (`R15`). | Entrée : poids `.pt` + `manifest.json`. Sortie : run MLflow + tag `@champion` |

</div>

<div class="sect3">

#### 5.2.2. 2. `vision_service/` : Moteur d’inférence vidéo

| Module | Rôle | Entrées / Sorties |
|----|----|----|
| `spot_helpers.py` | Fonctions sans interface graphique : conversion `mask.png` et `spots.json` (`read_spots_json`), chargement partagé (`load_spot_zones`), synchronisation `PUT /api/spots` (`R1`) et calcul d’occupation `R9` (`summarize_occupancy`). | Entrée : polygones ou `mask.png`. Sortie : `mask.png`, `spots.json`, sync API |
| `registry.py` | Télécharge le modèle `@champion` (`YOLOPredictor` ou `CNNPredictor`) depuis MLflow par HTTP (`mlflow-artifacts:/`), ou charge `cfg.yolo_model_path` si MLflow est absent. | Entrée : config MLflow. Sortie : instance `SpotPredictor` |
| `predictors.py` | Définit le contrat `SpotPredictor`, `YOLOPredictor` (`YOLOv8` + `ZoneIoUMatcher` accéléré par `shapely.STRtree`) et le découpage `crop_spot_bgr`. | Entrée : image BGR + liste `SpotZone`. Sortie : liste `SpotPrediction` |
| `cnn_predictor.py` | Définit le réseau `ParkingCNN` (`build_parking_cnn` et `preprocess_crop_rgb`) et `CNNPredictor` sur les vignettes découpées. | Entrée : image BGR + liste `SpotZone`. Sortie : liste `SpotPrediction` |
| `capture.py` | Lit une vidéo `.mp4` (ou flux V2) selon `frame_step`, en produisant `FramePacket` (`frame`, `video_time_sec`, `observed_at`). | Entrée : source vidéo. Sortie : flux `FramePacket` |
| `annotator.py` | Trace les polygones verts (`vacant`), rouges (`occupied`) ou gris (`unknown`), le `spot_id` et le bandeau calculé avec `summarize_occupancy` pour l’export `.mp4` (`R3`, `R9`). | Entrée : image + états. Sortie : image annotée ou `.mp4` |
| `publisher.py` | Envoie chaque message JSON `{spot_id, state, confidence, video_time_sec, observed_at, session_id}` sur MQTT (`parking/{id}/spots/{spot_id}/state`) avec reconnexion automatique (`R4`, `R12`). | Entrée : prédictions. Sortie : messages MQTT (QoS 1) |
| `service.py` et `config.py` | Boucle Docker principale : lit les spots via `load_spot_zones`, lit `capture.py`, appelle `predictor.predict()`, publie avec `publisher.py` et exporte l’éventuel `.mp4` annoté. | Orchestration `vision-service` |

</div>

<div class="sect3">

#### 5.2.3. 3. `backend/` : API REST en 3 couches (`api/`, `services/`, `db/`)

| Couche / Module | Rôle | Détails / Routes |
|----|----|----|
| `main.py` et `config.py` | Démarre FastAPI, crée les tables PostgreSQL, lance `MQTTConsumerWorker` et monte les routeurs avec la doc interactive Swagger `/docs`. | `GET /health`, `/docs` |
| `api/auth.py` | Authentification administrateur (`R14`) par `username` et `password` avec jeton JWT et cookie HttpOnly. | `POST /auth/login`, `/auth/logout`, `GET /auth/me` |
| `api/config.py` | Routes Admin pour enregistrer les places (`spot_id` unique, `R1`), la vidéo `.mp4` et les règles d’alerte (`R5`, `R11`), avec les helpers `_to_spot_list` et `_to_settings_out`. | `GET/PUT /api/spots`, `GET/PUT /api/settings` |
| `api/live.py` et `api/schemas.py` | Routes de lecture instantanée ou historique et schémas Pydantic de validation. | `GET /api/status`, `GET /api/history` (`R7`) |
| `services/security.py` | Hachage `bcrypt`, création/vérification des jetons JWT et dépendance `require_admin`. | Protection des routes Admin (`R14`) |
| `services/mqtt_worker.py` | S’abonne à `parking//spots//state` avec reconnexion automatique (`R12`), écrit chaque observation dans PostgreSQL (`R4`, `R6`) et appelle `AlertEngine`. | Worker MQTT vers DB |
| `services/alerts.py` | Vérifie `threshold_pct`, `hold_seconds` et `reactivation_pct` (`R5`, `R11`), bloque les alertes si une place est `unknown` (`R9`) et envoie l’e-mail via Resend (`ResendNotifier`). | API HTTPS Resend + `alert_events` |
| `db/session.py`, `db/models.py`, `db/repository.py` | Connexion SQLAlchemy, modèles ORM (6 tables) et `ParkingRepository` (requêtes optimisées et comptage par `Counter`). | SQLAlchemy vers PostgreSQL |

</div>

<div class="sect3">

#### 5.2.4. 4. `desktop_front_app/` : Client desktop CustomTkinter

<div class="paragraph">

Lancé sur le poste local via `uv run start:app`, ce client réutilise directement `vision_service/` (`registry.load_predictor`, `FrameAnnotator`, `MQTTPublisher`, `spot_helpers`) sans dupliquer l’inférence.

</div>

| Sous-package / Module | Rôle | Détails |
|----|----|----|
| `main.py` et `state.py` | Contrôleur `ParkingDesktopApp`, boucle d’affichage à vitesse `1x` et état thread-safe `AppState` (utilisant `summarize_occupancy`). | Point d’entrée `start:app` (`pyproject.toml`) |
| `sections/` (`login_section.py`, `draw_section.py`, `live_section.py`) | Écran de connexion Admin (`R14`), éditeur `Draw Spots` (rectangles sur la 1re image avec `fit_frame_size`, import `mask.png`) et vue `Live Occupancy`. | Interfaces CustomTkinter |
| `components/` (`navbar.py`, `model_controls.py`, `status_pills.py`) | Barre de navigation, commandes `Play` / `Pause`, vitesse `0.5x` à `2x`, `Auto-Restart`, interrupteur MQTT, badge `Model` et compteurs d’état. | Composants UI |
| `services/` (`auth_client.py`, `spots_io.py`, `playback.py`, `inference.py`) | Client JWT `/auth/login`, chargement et envoi des places via `load_spot_zones` et `persist_spots(…​, token=…​)`, lecture `.mp4` synchrone `1x` et worker `@champion`. | HTTP + MQTT (`1883`) + MLflow (`5001`) |

</div>

</div>

</div>

</div>

<div class="sect1">

## 6. Vue d’exécution

<div class="sectionbody">

<div class="paragraph">

Cette section décrit les deux parcours principaux : la préparation et l’évaluation hors-ligne dans MLflow, puis l’exécution vidéo avec stockage, alertes e-mail et affichage dans Grafana.

</div>

<div class="sect2">

### 6.1. Scénario 1 : Évaluation Deep Learning hors-ligne (`models_training` vers MLflow)

<div class="olist arabic">

1.  Création du masque caméra : l’administrateur se connecte dans `desktop_front_app/` (`Draw Spots`) pour dessiner les zones sur la 1re image ou importer un fichier `mask.png` avec `spot_helpers.py` (1 masque par vue caméra).

2.  Préparation du jeu de test (`build_dataset.py`) : le script sélectionne des images d’une vidéo `.mp4` avec `np.linspace`, lit les places depuis `mask.png` ou `spots.json` (`read_spots_json`), découpe les vignettes `empty/` et `not_empty/`, crée les aperçus `review_*.jpg` et génère `manifest.json` (`TC4`).

3.  Entraînement et benchmark (`train.py` et `evaluate.py`) :

    <div class="ulist">

    - En option, `train.py` entraîne `ParkingCNN` sur `empty/` et `not_empty/` avec `train_test_split` et sauve `models_training/artifacts/parking_cnn_best.pt`.

    - `evaluate.py` teste soit `YOLOPredictor`, soit `CNNPredictor` (`--predictor cnn`) sur le même `manifest.json` via `SpotPredictor.predict(frame, spots)`.

    </div>

4.  Promotion dans MLflow (`R15`) : les métriques (`Precision`, `Recall`, `F1-score`) et `confusion_matrix.png` partent vers MLflow (`localhost:5001`). Le meilleur modèle qui atteint `F1 >= 0,90` (seuil configurable via `--f1-threshold`) reçoit l’alias `@champion`.

</div>

</div>

<div class="sect2">

### 6.2. Scénario 2 : Exécution nominale sur vidéo enregistrée, alerte et Grafana

<div class="paragraph">

Prenons l’exemple d’un parking de 10 places (`P-01` à `P-10`) avec un seuil d’alerte réglé à `90 %` :

</div>

<div class="imageblock">

<div class="content">

<img src="docs/images/6_1_nominal_flow.png" style="width:100.0%" alt="Scénario nominal" />

</div>

<div class="title">

Figure 5. Scénario nominal : connexion Admin, modèle `@champion`, MQTT, Resend et Grafana

</div>

</div>

<div class="olist arabic">

1.  Configuration (`start:app` ou `/docs`) : l’administrateur se connecte (`POST /auth/login`, `R14`), enregistre les 10 places (`PUT /api/spots`, `R1`) et règle le seuil à `90 %` avec l’adresse e-mail (`PUT /api/settings`).

2.  Prédiction `@champion` (`vision-service` ou `start:app`) : `registry.py` charge `@champion` (`YOLOPredictor` ou `CNNPredictor`) depuis MLflow. Le lecteur vidéo envoie les images, le prédicteur classe chaque place (`R2`) et `annotator.py` génère en option le fichier `.mp4` annoté en vert et rouge (`R3`).

3.  Envoi MQTT (`R4`) : `publisher.py` publie chaque observation `{spot_id: "P-09", state: "occupied", video_time_sec, observed_at, session_id}` sur Mosquitto.

4.  Enregistrement et alerte (`backend`) : `MQTTConsumerWorker` écrit l’observation dans PostgreSQL (`R6`). Dès que 9 places sur 10 (`90 %`) sont occupées pendant `hold_seconds`, `AlertEngine` envoie un seul e-mail via Resend et note l’envoi dans `alert_events` (`R5`, `R11`).

5.  Affichage dans Grafana (`localhost:3000`) : toutes les `5 s`, Grafana lit PostgreSQL pour afficher la jauge à `90 %`, l’état des 10 places, l’historique sur la période choisie (`R7`) et le journal des alertes.

</div>

</div>

<div class="sect2">

### 6.3. Extension future (V2) : Perte de flux vidéo en direct (`R8` à `R10`, `R12`)

<div class="imageblock">

<div class="content">

<img src="docs/images/6_2_stream_loss_recovery.png" style="width:100.0%" alt="Scénario perte de flux et reprise" />

</div>

<div class="title">

Figure 6. Scénario d’évolution V2 : perte de flux vidéo, état `unknown` et reprise automatique

</div>

</div>

<div class="paragraph">

Si une future version lit une caméra IP/RTSP en direct (`R8`) et qu’aucune image n’arrive pendant plus de `10 s`, les places passent à l’état `unknown` (`R9`). La sécurité déjà présente dans `AlertEngine` suspend le taux d’occupation et bloque les e-mails Resend jusqu’au retour du flux (`R12`).

</div>

</div>

</div>

</div>

<div class="sect1">

## 7. Vue de déploiement

<div class="sectionbody">

<div class="paragraph">

Le système s’installe et démarre de la même manière sur macOS, Windows et Linux (`R18`) grâce à Docker Compose pour les services serveur et `uv` (`pyproject.toml` et `uv.lock`) pour l’entraînement, le test des modèles et l’application desktop CustomTkinter.

</div>

<div class="imageblock">

<div class="content">

<img src="docs/images/7_1_deployment.png" style="width:100.0%" alt="Vue de déploiement" />

</div>

<div class="title">

Figure 7. Vue de déploiement : Docker Compose, MLflow et exécution locale

</div>

</div>

<div class="sect2">

### 7.1. Services Docker Compose

| Conteneur | Rôle et configuration | Ports / Volumes |
|----|----|----|
| `vision-service` | Exécute `service.py` sans interface graphique (`capture.py`, `registry.py`, `@champion`, `annotator.py`, `publisher.py`) sur les vidéos `.mp4` montées dans `/data`. | Réseau Docker interne ; volume `./data:/data` |
| `mosquitto` | Broker MQTT qui relie la détection vidéo et le backend. | `1883` (interne et hôte) |
| `backend-api` | API FastAPI (`api/`, `services/`, `db/`) sans page HTML maison : expose Swagger `/docs`, la connexion Admin (`R14`), les routes REST, `MQTTConsumerWorker` et `ResendNotifier`. | `8000:8000` |
| `postgres` | Base PostgreSQL 16 persistante (`parkings`, `spots`, `observations`, `alert_rules`, `alert_events`, `admin_users`). | `5432:5432`, volume `pg_data` |
| `grafana` | Grafana OSS : unique tableau de bord (compteurs live, état par place, historique et alertes) en lecture seule sur PostgreSQL. | `3000:3000`, volume `grafana_data` |
| `mlflow` | Serveur MLflow lancé avec `--serve-artifacts --artifacts-destination /mlflow/artifacts` pour recevoir les fichiers `.pt` et graphiques par HTTP (`mlflow-artifacts:/`). | `5001:5000`, volume `mlflow_data` |

</div>

<div class="sect2">

### 7.2. Outils lancés en local sur la machine hôte (`uv run`)

<div class="ulist">

- `models_training` (`build_dataset.py`, `train.py`, `evaluate.py`) : tourne sur le poste local via `uv run python -m models_training…​` pour préparer `frames/`, `empty/`, `not_empty/` et `manifest.json`, entraîner `ParkingCNN`, évaluer YOLO ou CNN et envoyer `@champion` vers <a href="http://localhost:5001" class="bare"><code>http://localhost:5001</code></a>.

- `desktop_front_app/` et `vision_service.spot_helpers` : l’application desktop CustomTkinter (`uv run start:app`) fournit l’écran de connexion, `Draw Spots` et la vue `Live Occupancy`, tandis que `python -m vision_service.spot_helpers --load-mask …​` permet l’import rapide en ligne de commande. Quand vous utilisez `start:app`, lancez uniquement les 5 services Docker centraux (`docker compose up -d postgres mosquitto mlflow grafana backend-api`) pour éviter que `vision-service` en conteneur publie des messages MQTT en même temps. Aucun code GUI n’existe dans le conteneur `vision-service`.

</div>

<div class="admonitionblock note">

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<tbody>
<tr>
<td class="icon"><em></em></td>
<td class="content"><div class="paragraph">
<p>Évolution future (V2) : la documentation garde en réserve un profil <code>stream-simulator</code> (<code>MediaMTX</code> et <code>FFmpeg</code> sur les ports <code>8554</code> et <code>8888</code>) ainsi qu’un pipeline <code>.github/workflows/ci-cd.yml</code> pour d’éventuelles caméras en direct.</p>
</div></td>
</tr>
</tbody>
</table>

</div>

</div>

</div>

</div>

<div class="sect1">

## 8. Concepts transverses

<div class="sectionbody">

<div class="paragraph">

Cette section explique le schéma PostgreSQL, le cycle de vie des modèles dans MLflow et les règles communes de calcul et de sécurité.

</div>

<div class="sect2">

### 8.1. Modèle de données relationnel (PostgreSQL)

<div class="paragraph">

Les tables sont créées dans PostgreSQL (`infra/postgres/init.sql`) selon le schéma ci-dessous :

</div>

<div class="imageblock">

<div class="content">

<img src="docs/images/8_1_er_diagram.png" style="width:100.0%" alt="Schéma PostgreSQL" />

</div>

<div class="title">

Figure 8. Schéma Entité-Relation PostgreSQL

</div>

</div>

| Table | Rôle et règles d’intégrité |
|----|----|
| `parkings` | Enregistre le nom du parking, le type de source (`mp4`) et le chemin vidéo. |
| `spots` | Enregistre les polygones (`polygon_json`) d’un masque caméra avec la contrainte unique `UK_parking_spot(parking_id, spot_id)` (`R1`). |
| `observations` | Garde chaque état (`occupied`, `vacant`, `unknown`) avec `session_id`, `video_time_sec` (position dans la vidéo `.mp4`) et `processed_at` (heure réelle de réception) pour distinguer une relecture d’une nouvelle capture (`R6`). |
| `alert_rules` | Stocke `threshold_pct`, `hold_seconds`, `reactivation_pct`, `recipient_email` et `is_armed` pour chaque parking. |
| `alert_events` | Garde la trace de chaque alerte (`channel = 'resend'`, taux constaté, statut, date), affichée ensuite dans Grafana. |
| `admin_users` | Stocke les comptes administrateurs (`username` unique et `password_hash` `bcrypt`). |

</div>

<div class="sect2">

### 8.2. Cycle de vie des modèles (`models_training` et MLflow)

<div class="olist arabic">

1.  Un masque par vue caméra (`TC1`) : toutes les vidéos d’un même angle fixe (matin, nuit, pluie) réutilisent le même fichier `mask.png` ou `spots.json`. Vous créez un nouveau masque (`Draw Spots` ou `spot_helpers.py`) seulement si la caméra bouge.

2.  Préparation et comparaison (`YOLOPredictor` et `CNNPredictor`) : `build_dataset.py` crée `frames/`, `empty/`, `not_empty/` et `manifest.json`. `train.py` peut entraîner `ParkingCNN`, puis `evaluate.py` mesure les deux approches sur le même jeu de test avec `scikit-learn`.

3.  Stockage MLflow et promotion `@champion` (`R15`) :

    <div class="ulist">

    - Les métriques (`Precision`, `Recall`, `F1-score`) et `confusion_matrix.png` sont envoyées au serveur MLflow.

    - Grâce à `--serve-artifacts --artifacts-destination /mlflow/artifacts`, les poids `.pt` sont gardés dans le volume Docker `mlflow_data` via HTTP (`mlflow-artifacts:/`). Le meilleur modèle atteignant `F1 >= 0,90` obtient l’alias `@champion`.

    </div>

4.  Contrôle du stockage local (`TC5`) : les poids `.pt` et vidéos `.mp4` (`data/videos/`) restent hors Git grâce au fichier `.gitignore`.

</div>

</div>

<div class="sect2">

### 8.3. Règles communes de calcul, d’alertes et de sécurité

<div class="ulist">

- Calcul d’occupation (`R3`, `R9`) : la fonction partagée `summarize_occupancy()` (`vision_service/spot_helpers.py`) et `ParkingRepository` (`backend/db/repository.py`) comptent les états avec `Counter`. Une place `unknown` n’est jamais comptée comme libre et bloque le calcul de pourcentage ainsi que les alertes dans `AlertEngine`.

- Hystérésis des alertes (`R5`, `R11`) : l’e-mail Resend part une seule fois quand l’occupation reste au-dessus de `threshold_pct` pendant `hold_seconds`, puis `is_armed` passe à `false` tant que le taux reste supérieur ou égal à `reactivation_pct`.

- Sécurité (`R14`) : `PUT /api/spots` et `PUT /api/settings` demandent un jeton JWT ou un cookie valide obtenu après vérification `bcrypt` sur `POST /auth/login`.

</div>

</div>

</div>

</div>

<div class="sect1">

## 9. Décisions d’architecture (ADR)

<div class="sectionbody">

<div class="paragraph">

Cette section explique pourquoi l’équipe a choisi chaque brique technique pour répondre aux exigences `R1` à `R18` tout en gardant un code court (`OC1`).

</div>

<div class="sect2">

### 9.1. ADR-01 : Contrat unifié `SpotPredictor` (`YOLOPredictor` par défaut et `CNNPredictor` léger)

<div class="dlist">

Problème  
Trouver si chaque place est `occupied` ou `vacant` (`R2`, `R15` `F1 >= 0,90`) avec un code simple, tout en comparant YOLO + IoU et un petit réseau CNN sur le même `manifest.json`.

Options comparées  
<div class="olist arabic">

1.  Maintenir trois gros modèles CNN séparés (`SimpleCNN`, `MobileNetV3`, `ResNet-18`) dans un module `ml_pipeline/` à part.

2.  Unifier `YOLOPredictor` (YOLOv8 + `ZoneIoUMatcher` avec `shapely.STRtree`, mode par défaut) et un seul classifieur léger `CNNPredictor` (`ParkingCNN` entraîné dans `models_training/train.py`) sous le même contrat `SpotPredictor`.

</div>

Décision  
Garder `YOLOPredictor` par défaut et proposer `CNNPredictor` sur vignettes (`empty/` et `not_empty/`), évalués ensemble dans `models_training/evaluate.py` (`--predictor yolo|cnn`) et publiés sous `@champion` dans MLflow (`R15`).

</div>

</div>

<div class="sect2">

### 9.2. ADR-02 : MLflow Tracking et Registry avec `--serve-artifacts`

<div class="dlist">

Problème  
Comparer les variantes de modèles objectivement (`R15`) et permettre au poste local comme au conteneur `vision-service` de télécharger les fichiers `.pt` sans souci de chemin disque (`R18`).

Décision  
Lancer MLflow dans Docker avec `--serve-artifacts --artifacts-destination /mlflow/artifacts` (transport HTTP `mlflow-artifacts:/`, volume `mlflow_data`). Seul un modèle validé reçoit l’alias `@champion`.

</div>

</div>

<div class="sect2">

### 9.3. ADR-03 : MQTT comme unique bus d’événements backend

<div class="dlist">

Problème  
Séparer l’analyse vidéo de l’écriture en base et des alertes (`R4`, `R12`) sans ajouter de WebSockets, SSE ou MJPEG devenus inutiles sans front-end web (`OC1`).

Décision  
Utiliser Mosquitto MQTT comme seul bus asynchrone vers `backend/services/mqtt_worker.py`. Les protocoles WebSocket, HTTP MJPEG et SSE sont absents du projet.

</div>

</div>

<div class="sect2">

### 9.4. ADR-04 : PostgreSQL et Grafana comme unique tableau de bord

<div class="dlist">

Problème  
Afficher les compteurs en direct, l’état par place, les courbes d’historique (`R7`) et le journal des alertes sans développer de site HTML/JS.

Décision  
Enregistrer toutes les observations et alertes dans PostgreSQL et utiliser Grafana (`localhost:3000`, rafraîchissement `5 s`) comme seul tableau de bord utilisateur.

</div>

</div>

<div class="sect2">

### 9.5. ADR-05 : Backend FastAPI en 3 couches (`api/`, `services/`, `db/`), helpers `spot_helpers.py` et client CustomTkinter

<div class="dlist">

Problème  
Organiser clairement le serveur tout en gardant un outil simple et sécurisé pour dessiner les places (`R1`) et piloter la vidéo en local.

Décision  
Découper `backend/` en `api/` (REST et Swagger `/docs`), `services/` (`security`, `mqtt_worker`, `alerts`) et `db/` (SQLAlchemy/PostgreSQL). Regrouper les fonctions partagées (conversion `mask.png` / `spots.json`, `load_spot_zones`, `summarize_occupancy`) dans `vision_service/spot_helpers.py`, puis les réutiliser depuis `desktop_front_app/` (CustomTkinter, sans Flet) et `models_training/`.

</div>

</div>

<div class="sect2">

### 9.6. ADR-06 : Resend et journal PostgreSQL pour les alertes

<div class="dlist">

Problème  
Prévenir vite le gestionnaire par e-mail quand le parking sature, sans envoyer plusieurs messages identiques (`R5`, `R11`).

Décision  
Appeler l’API Resend avec durée de maintien (`hold_seconds`) et hystérésis (`reactivation_pct`), et enregistrer chaque envoi dans la table `alert_events`.

</div>

</div>

<div class="sect2">

### 9.7. ADR-07 : Vidéos `.mp4` enregistrées et Docker Compose avec `uv`

<div class="dlist">

Problème  
Garantir une démonstration reproductible sur n’importe quelle machine sans caméra IP ni simulateur 3D lourd (`TC2`, `R18`).

Décision  
Lire des fichiers `.mp4` dans `./data/videos/` (avec export optionnel d’une vidéo annotée), gérer les dépendances uniquement dans `pyproject.toml` et `uv.lock`, et orchestrer la pile avec `docker-compose.yml`.

</div>

</div>

</div>

</div>

<div class="sect1">

## 10. Exigences de qualité

<div class="sectionbody">

<div class="paragraph">

Cette section relie les objectifs de qualité (`R15` à `R18`), la sécurité et la fiabilité à des scénarios de test concrets (`OC3`).

</div>

<div class="sect2">

### 10.1. Arbre de qualité

<div class="imageblock">

<div class="content">

<img src="docs/images/10_1_quality_tree.png" style="width:100.0%" alt="Arbre de qualité" />

</div>

<div class="title">

Figure 9. Arbre de qualité du système Smart Parking

</div>

</div>

</div>

<div class="sect2">

### 10.2. Scénarios d’évaluation et critères de validation

| Réf. | Qualité visée | Scénario de test | Critère attendu |
|----|----|----|----|
| `R15` | Précision et évaluation DL | Construire un manifeste vérifié (`models_training/build_dataset.py`) et comparer `YOLOPredictor` (`yolov8n-obb.pt` / `yolov8n.pt`) et `CNNPredictor` (`ParkingCNN`) via `models_training/evaluate.py` (`TC4`) dans MLflow. | `F1-score >= 0,90` visé sur `occupied` pour `@champion`, avec `Precision`, `Recall` et `confusion_matrix.png` visibles dans MLflow. |
| `R16` | Réactivité | Publier les observations d’une vidéo `.mp4` sur MQTT et mesurer le temps jusqu’à l’enregistrement en base et la vérification d’alerte. | Enregistrement et évaluation en `3 s` maximum (95 % des cas) et affichage dans Grafana au rafraîchissement (`5 s`). |
| `R11` | Anti-spam d’alerte | Faire passer l’occupation de `80 %` à `90 %` pendant `hold_seconds`, monter à `100 %`, descendre à `85 %`, puis repasser sous `80 %`. | Un seul e-mail Resend envoyé et noté dans `alert_events` tant que l’occupation ne redescend pas sous `reactivation_pct`. |
| `R12`, `R17` | Continuité et reconnexion MQTT | Couper puis relancer `mosquitto` pendant `15 s` durant une lecture `.mp4` et vérifier la reprise des écritures PostgreSQL. | `MQTTPublisher` et `MQTTConsumerWorker` se reconnectent automatiquement sans erreur ni perte de stabilité. |
| `R14` | Sécurité des accès | Appeler `PUT /api/spots` ou `PUT /api/settings` sans jeton Admin, puis avec un jeton obtenu via `POST /auth/login`. | L’appel sans connexion renvoie `HTTP 401` ou `403` ; l’appel avec session Admin réussit. |
| `R18` | Reproductibilité | Installer l’environnement avec `uv sync`, exécuter `uv run pytest` et démarrer `docker compose up -d`. | Tous les tests `pytest` passent (`100 %`) et les services (`postgres`, `mosquitto`, `mlflow`, `grafana`, `backend-api`, `vision-service`) démarrent proprement. |

</div>

</div>

</div>

<div class="sect1">

## 11. Risques et dette technique

<div class="sectionbody">

<div class="paragraph">

Ce tableau liste les principaux risques techniques du projet et la façon de les limiter :

</div>

| Risque | Probabilité | Impact | Mesure prévue |
|----|----|----|----|
| Changement d’angle caméra ou de résolution | Moyenne | Élevé | Garder la règle d’un masque par vue caméra (`TC1`) : utiliser `desktop_front_app/` (`Draw Spots`) ou `vision_service/spot_helpers.py` pour redessiner ou importer le nouveau masque. |
| Conditions difficiles (nuit, pluie, ombres) | Moyenne | Élevé | Tester plusieurs séquences vidéo (`TC4`), comparer `yolov8n-obb.pt`, `yolov8n.pt` et `ParkingCNN`, puis régler `--conf`, `--iou` et `overlap_mode` dans MLflow (`R15`). |
| Évaluation faussée sur des labels brouillons | Moyenne | Élevé | Toujours vérifier les images `review_*.jpg` générées par `models_training/build_dataset.py` avant d’utiliser `manifest.json` comme référence (`TC4`). |
| Charge CPU élevée sans carte graphique | Élevée | Moyen | Utiliser des modèles légers (`yolov8n-obb.pt`, `yolov8n.pt` ou `ParkingCNN`) et ajuster `frame_step` (par exemple `15`). |
| Taille des fichiers locaux (vidéos et MLflow) | Faible | Moyen | Ignorer `data/`, `*.pt` et `mlartifacts/` dans `.gitignore`, échantillonner des images espacées et garder des vidéos de démonstration de taille raisonnable. |
| Panne temporaire de Resend ou Mosquitto | Faible | Moyen | Enregistrer le statut (`sent`, `dry_run`, `failed`) dans `alert_events` (visible dans Grafana) et laisser la reconnexion automatique MQTT reprendre les échanges (`R12`). |

</div>

</div>

<div class="sect1">

## 12. Glossaire

<div class="sectionbody">

| Terme | Synonyme / Sigle | Définition dans le projet |
|----|----|----|
| Place (`Spot`) | `spot_id` | Zone délimitée par un polygone sur l’image de la caméra pour identifier une place de parking unique (`R1`). |
| Masque caméra | `mask.png` / `spots.json` | Image binaire (rectangles blancs sur fond noir) ou fichier JSON listant les polygones d’une vue caméra (1 masque partagé entre toutes les vidéos du même angle). |
| `SpotPredictor` | Contrat prédictif | Interface Python commune (`predict(frame, spots)`) suivie par `YOLOPredictor` et `CNNPredictor` pour charger et tester tout modèle `@champion`. |
| YOLO | You Only Look Once | Modèle de détection d’objets qui repère les véhicules (`car`, `truck`, `bus`, `motorcycle`, classes OBB), reliés ensuite aux places par IoU (`YOLOPredictor`). |
| `ParkingCNN` | `CNNPredictor` | Petit réseau de neurones convolutif PyTorch qui classe directement la vignette découpée de chaque place comme `empty` ou `not_empty`. |
| IoU | Intersection over Union | Ratio entre l’aire commune et l’aire totale qui mesure le chevauchement entre un véhicule détecté et une zone de place (accéléré via `shapely.STRtree`). |
| F1-score | Indice F1 | Moyenne harmonique de `Precision` et `Recall`, avec une cible `>= 0,90` sur la classe `occupied` (`R15`). |
| Hystérésis | Seuil de retour | Règle qui sépare le seuil d’alerte (ex. `90 %`) du seuil de réarmement (ex. `< 80 %`) pour éviter les e-mails répétés (`R11`). |
| MQTT | MQ Telemetry Transport | Protocole de messagerie léger publish/subscribe (`mosquitto`) entre `vision_service` et `backend/services/mqtt_worker.py`. |
| MLflow | Tracking & Registry | Outil MLOps qui archive les métriques, matrices de confusion et modèles versionnés (`@champion`, `--serve-artifacts`). |
| Grafana | Tableau de bord unique | Interface qui lit PostgreSQL pour montrer l’état des places, les compteurs, l’historique (`R7`) et le journal des alertes. |
| Resend | Service e-mail | API HTTPS utilisée pour envoyer les alertes de saturation au gestionnaire (`R5`, `R11`). |

</div>

</div>

<div class="sect1">

## 13. Ressources

<div class="sectionbody">

| Sujet | Description | Lien |
|----|----|----|
| IoU (Intersection over Union) | Explication visuelle du calcul de recouvrement entre deux boîtes englobantes (utilisé pour associer les véhicules détectés par YOLO aux zones de places). | [Vidéo YouTube : IoU](https://youtu.be/RgQbweTwrkU?si=v-k-uAZ0qvlS3zsy) |

</div>

</div>
