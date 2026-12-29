# Reproduire GP–Dupire sur TXO

GP–Dupire V2 estime une surface de volatilité locale à partir d’une partie des cotations d’options sur indice taïwanais (TXO). Ce guide explique comment installer la bibliothèque, reproduire les estimations et vérifier les prix sur les strikes masqués.

[Accueil](../README.md) · [Données](../DATA_NOTICE.md) · [Méthode](MODEL.fr.md) · [V2](V2.fr.md) · [Preuve et limites](STATIC_ARBITRAGE.fr.md) · [Comparaison appariée](PAIRED.fr.md)

## 1. Construire une wheel sur Windows

Utilise PowerShell à la racine du dépôt ou du ZIP décompressé. Un chemin court facilite les compilations Windows. L’environnement de référence utilise CPython 3.12 x64. L’installateur crée `.venv`, compile le C++17 avec Zig fourni par pip, conserve la wheel dans `dist` et contrôle le moteur. L’option CUDA ajoute NVRTC. Il faut un pilote NVIDIA compatible sur la machine.

```powershell
py -3.12 .\build_install.py --locked --device cuda --gpu-id 0 --test
$py = ".\.venv\Scripts\python.exe"
& $py -m better_dupire doctor --device cuda --gpu-id 0
& $py .\examples\price.py
```

Pour le CPU, remplace `--device cuda` par `--device cpu` dès l’installation. L’installation nécessite les paquets Python. Une fois ceux-ci installés, les calculs utilisent les données embarquées. Aucune extraction des anciens correctifs n’est nécessaire.

## 2. Vérifier les résultats conservés

```powershell
& $py .\reproduce.py verify --out runs\audit_windows
```

Choisis un répertoire de sortie inédit ou omets `--out` pour un contrôle temporaire. Cette commande vérifie les empreintes, le moteur CPU, les cotations et les masques. Elle réévalue les prix à partir des ajustements archivés, recalcule les scores et intervalles, puis contrôle les écarts calendaires. Elle ne relance aucune optimisation. Son succès atteste la cohérence du dossier conservé.

## 3. Choisir son recalcul

**Reprendre uniquement la comparaison à paires communes** avec la sélection Windows incluse, recalibrer les deux moteurs et rejouer les épisodes du papier.

```powershell
& $py .\reproduce.py paired --device cuda --gpu-id 0 --workers 8 --out runs\paired
```

**Tout recalibrer depuis les cotations** en incluant les modèles historiques, la sélection de V2, les régimes, les deux comparateurs supplémentaires et les contrôles. Cette commande est autonome. Il est inutile de lancer `paired` avant.

```powershell
& $py .\reproduce.py full --device cuda --gpu-id 0 --workers 8 --out runs\full
```

**Suivre la progression** depuis un deuxième terminal ouvert dans le même dossier. Ctrl+C dans ce deuxième terminal interrompt uniquement le suivi.

```powershell
.\.venv\Scripts\python.exe .\reproduce.py status --out runs\full --watch
```

Après une interruption du calcul, relance la même commande avec `--resume`. Les empreintes des étapes achevées sont vérifiées. Une étape inachevée peut être reprise au dernier point de contrôle ou recommencée. Conserve les fichiers de travail jusqu’à la fin et utilise une sortie différente pour chaque configuration.

## 4. Lire les résultats

**Sur les options TXO, GP–Dupire V2 surpasse deux modèles de l’état de l’art, eSSVI et SANOS, en RMSE sur les prix masqués.** Quand seuls cinq strikes proches du forward sont visibles, la RMSE baisse de **54,40 % face à eSSVI** et de **55,48 % face à SANOS**. Quand les strikes visibles sont répartis sur le smile, les gains atteignent respectivement **27,79 %** et **6,30 %**. Les [intervalles de confiance ajustés](../README.md#same-session-reconstruction) couvrent les quatre comparaisons sur le panel TXO de 2025–2026.

| Fichier sous `runs/full` | Lecture |
|---|---|
| `progress.json` | État, phase, horodatages, versions et empreintes |
| `bench/01cu-1/v2/ablation.csv` | Effet de l’historique à réglages constants. Le premier passage CPU s’appelle `01cp-1`. |
| `bench/01cu-1/v2/solvers.json` | Plafonds, solutions aux bornes et qualité des ajustements SVI |
| `paired/couverture.csv` | Carnets du jour, sélection étendue et calibrations antérieures |
| `paired/scores.csv` | Choisir `design=matched` et `scope=strict` pour la comparaison directe sur le masque original |
| `paired/intervalles.csv` | Gain de RMSE et intervalles par blocs de dates |
| `comparators/selection.json` | Paramètres SANOS sélectionnés avant le test |
| `audit/comparateurs.csv` | Comparaisons à eSSVI et SANOS sur clés communes |
| `audit/bilan.csv` | Test calendaire sur les points observables |
| `audit/price_drift.csv` | Écarts par rapport aux prix de référence et nombre de carnets concernés |
| `audit/comparison.json` | Concordance du noyau de contrôle et de l’ensemble des prix testés |

Les **833 carnets stricts** conservent le masque initial. Les 1 292 carnets du jour englobent également des grilles adaptées. Les **1 312 carnets** incluent 20 calibrations antérieures. Les 70 974 lignes des deux protocoles représentent 42 949 cotations distinctes. Les deux RMSE se lisent séparément.

Une différence numérique doit être signalée même si le calcul aboutit. Vérifie `all_prices_within_tolerance` avant d’annoncer une concordance intégrale. Les calculs CPU, GPU et les bibliothèques de résolution peuvent différer. Les résultats locaux restent intacts.

## 5. Mesurer CPU et CUDA

```powershell
& $py .\research\benchmark\bench_cli.py bench --devices both --gpu-id 0 --workers 8 --repeat 3 --out runs\timing
& $py .\research\benchmark\bench_cli.py verify --out runs\timing
```

Il s’agit de six passages, soit trois par moteur. Ils s’arrêtent à la première comparaison aux régimes. La recherche étendue de paires et les contrôles supplémentaires de la commande `full` ont un périmètre différent. Consulter le [protocole de mesure](BENCHMARK.fr.md).
