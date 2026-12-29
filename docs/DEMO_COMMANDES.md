# Commandes de démonstration et résultats attendus

Toutes les commandes se lancent dans PowerShell, depuis `C:\dev\bvmt-insight`, venv activé.
Le PDF de test est l'extrait BIAT 2024 (pages 136 à 200) dans `data\raw_biat_136_200_test`.

## 1. Infrastructure
```powershell
docker compose up -d
docker compose ps
```
**Attendu :** deux services (`qdrant`, `db`) à l'état `running` / `healthy`.
Tableau de bord : http://localhost:6333/dashboard

## 2. Ingestion d'une collection propre
```powershell
.venv\Scripts\python.exe scripts\ingest.py --raw-dir data\raw_biat_136_200_test --collection bvmt_c128 --child-words 128 --overlap 16 --parent-words 512 --recreate
```
**Attendu (extraits du journal) :**
- `1 document(s) trouvé(s)` puis `BIAT_2024.pdf -> N chunks` (N de l'ordre de 350 à 400, tableaux inclus).
- `Modèle ... max_seq_length=128 tokens, X/N chunks (Y%) dépassent la limite` : diagnostic de
  troncature. Les chunks trop longs sont redécoupés automatiquement (texte par fenêtres de mots,
  tableaux par groupes de lignes avec l'en-tête répétée) : Y doit être proche de 0 %, et N est plus
  grand qu'avec `--no-token-limit`.
- Pour montrer le problème corrigé, ingère aussi `--collection bvmt_c128_raw --no-token-limit` :
  Y est alors élevé (avertissement au-dessus de 20 %) et les chiffres en fin de chunk ne sont pas
  vectorisés. Comparer les deux collections avec le benchmark de l'étape 5.
- `Terminé. Points dans 'bvmt_c128' : N`.

## 3. Vérifier la collection
```powershell
Invoke-RestMethod http://localhost:6333/collections/bvmt_c128 | ConvertTo-Json -Depth 6
```
**Attendu :** `points_count` égal à N. `indexed_vectors_count: 0` est normal : sous le seuil
d'indexation par défaut (20 000 Ko de vecteurs), Qdrant fait une recherche exacte sans graphe HNSW.

## 4. Recherche sémantique avec et sans filtre
```powershell
.venv\Scripts\python.exe scripts\search_test.py --collection bvmt_c128 --query "Quel est le résultat net de l'exercice 2024 ?" --top-k 5
.venv\Scripts\python.exe scripts\search_test.py --collection bvmt_c128 --query "capital social" --societe biat --exercice 2024 --lang fr
```
**Attendu :** 5 résultats avec score, `BIAT_2024.pdf`, page, société `biat`, exercice `2024`, type `text`
ou `table`. La page 29 (compte de résultat) devrait idéalement apparaître pour la première question ;
si elle est absente, c'est la limite de la recherche dense sur des tableaux de chiffres, que
la recherche hybride corrige. Avec filtres, tous les résultats respectent société, exercice et langue.

## 5. Comparer deux tailles de chunk (livrable benchmark)
```powershell
.venv\Scripts\python.exe scripts\ingest.py --raw-dir data\raw_biat_136_200_test --collection bvmt_c64 --child-words 64 --overlap 8 --parent-words 256 --recreate
.venv\Scripts\python.exe scripts\benchmark_chunking.py --collections bvmt_c64 bvmt_c128 --docs BIAT_2024
```
**Attendu :** un tableau `Collection | Hit@1 | Hit@5 | MRR` sur 8 questions (recherche dense seule,
niveau page). Recopier les valeurs dans `docs/benchmark_chunking.md` et choisir la taille avec le meilleur Hit@5.

## 6. Contrôles automatiques en parallèle (sans Docker)
```powershell
.\scripts\run_checks.ps1
```
**Attendu :** trois blocs `ruff : OK`, `pytest : OK`, `golden : OK` (le jeu de référence est vérifié contre
le PDF ; les questions dont le PDF est absent sont ignorées, pas en échec).

## 7. Baseline lexicale sans Qdrant (mesurée)
```powershell
.venv\Scripts\python.exe scripts\evaluate_golden.py --offline --no-ocr --raw-dir data\raw_biat_136_200_test --docs BIAT_2024
```
**Attendu :** `BM25 seul` avec Hit@5 autour de 0,5 à 0,6 sur ces 8 questions (valeur mesurée : 0,62 avec
des chunks de 128 mots). Les 8 questions sont peu nombreuses : ne pas conclure sur de petites différences.
