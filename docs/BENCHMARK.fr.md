# Méthode et limites du protocole JCF 3

## Périmètre et provenance

Les données 1.0.0 restent figées. La commande intégrale vérifie le manifeste du package, charge 499 017 lignes TXO, estime le prior sur 2018–2022, choisit les hyperparamètres sur 2023–2024 et évalue les masques mensuels du 2 janvier 2025 au 22 décembre 2026. Les 717 carnets distributed et 595 carnets sparse représentent 32 674 et 38 300 cibles. Le même contrat peut appartenir aux deux protocoles. Les scores sont séparés. L’évaluation mensuelle concerne l’estimation à la même séance. Le rejeu temporel est une expérience distincte.

Le moteur `research/benchmark/origin/terminal.py` est identique octet par octet au module du supplément de l’auteur, `JCF_Rejeu_Dupire_Windows.zip`, réplication `windows-20261123T004757423667Z`, dossier `Replication/regime_pricing`. Son empreinte SHA-256 est `80cc148f51d04a54790995de5a77031097732b16e2bbeb1ecbfb009e2459ff3a`. Les modules `bass.py` et `lift.py` sont également repris du supplément. Le fichier `temporal.py` reprend les classes de dynamique atomique et de filtrage. Les fonctions de sélection, de portage et l’exception d’infaisabilité sont extraites des modules de la réplication du premier patch. La licence des composants Dupire Identify est conservée dans `research/benchmark/origin/LICENSE`. Le reste du code de recherche conserve ses conditions d’utilisation. Voir [Berrada, SSRN 7761918](https://doi.org/10.2139/ssrn.7761918) et [l’attribution des données](../DATA_NOTICE.md).

Les sources Python du calcul V2 sont conservées dans `research/benchmark/v2`. L’exporteur du patch Windows utilise à présent le moteur demandé des deux côtés et vérifie sa concordance avec l’estimation native du même passage. Pour rester compatible avec le lecteur V2, le fichier de paramètres porte le nom historique `windows.npz` pour les deux moteurs. Le système et le moteur effectifs sont indiqués par `courbes/bilan.json`, `v2/signature.json` et `native/run.json`. La présence de ce fichier ne certifie jamais une exécution Windows.

## Comparaisons mensuelles

On construit une clé unique avec protocole, date, nombre de jours, strike et sens call ou put. Aucun strike de test ne sert à former une paire d’apprentissage du même masque. Le recalcul de la V2 en ordre chronologique vérifie les 70 974 prix au seuil de 0,00001 point. Les cotations des deux jambes de chaque cible sont exclues de la calibration à régimes. Seuls les strikes et les sens demandés sont transmis au moteur pour l’évaluation finale.

Les intensités du modèle original sont 0, 0,5, 1, 1,5 et 2. La validation laisse une paire de côté à tour de rôle et réestime le portage. Il faut au moins trois paires pour pouvoir conserver deux strikes dans chaque pli. Un paramètre doit réussir tous les plis. Les contraintes de martingale et de fourchette du modèle initial sont maintenues. Si la résolution numérique échoue, la reprise du premier patch résout le même problème d’entropie relative dans une base de fonctions affines par morceaux. Elle conserve les seuils d’acceptation. Les colonnes `observed_retry` et `parity_retry` identifient ces cas. Le statut et les paramètres sont dans `ajustements.json.gz`. Une infaisabilité explicite ne déclenche pas de relâchement des contraintes.

| Colonne | Données autorisées | Interprétation |
|---|---|---|
| Regime_original | Deux jambes réelles à chaque strike visible et portage issu de ces paires | Cas strict. Prix vide si une paire manque ou si la validation échoue. |
| Regime_disponible | Ensemble de toutes les paires réelles complètes parmi les strikes visibles | Même algorithme terminal et mêmes règles de sélection, avec une grille d’apprentissage éventuellement réduite. |
| Regime_parite | Jambe OTM du protocole, forward et actualisation communs, jambe complémentaire par parité | Adaptation à information OTM identique sur l’ensemble de la population. |
| Regime_complet | Original, puis paires disponibles si nécessaire, puis parité si le calcul observé échoue | Stratégie composite définie avant la lecture des scores. La colonne route distingue les trois origines. |

Pour la parité, on reprend les deux bornes OTM et on ajoute D × |F − K| pour la jambe complémentaire. Le portage final est fixé à celui du benchmark. La sélection interne garde l’algorithme initial. La paire reconstruite ne fournit aucune observation supplémentaire. Le modèle strict a accès aux deux cotations réelles et infère son propre portage. Les entrées ne sont donc pas identiques à celles du GP. Les scores appariés recalculent aussi la RMSE de Dupire V2 sur chaque sous-ensemble exact. Laisser moins de paires réelles peut rendre l’extrapolation difficile. Pour le rapport principal, présenter la ligne stricte et la ligne à information OTM commune en donnant les effectifs.

## Bornes sur la population entière

Soit N le nombre de prix d’un protocole, O le sous-ensemble où le modèle fournit un prix et S la somme de ses erreurs quadratiques sur O. Si les prédictions de O ne changent pas, toute extension aux autres cibles a une RMSE au moins égale à √(S/N). Les erreurs quadratiques omises sont non négatives. Cette borne est optimiste puisqu’elle autorise une erreur nulle sur tous les prix manquants. Aucune observation absente n’est remplie dans le fichier de prix.

Si la somme complète des erreurs quadratiques V2 est B, le seuil de RMSE des prix manquants nécessaire pour égaler V2 est √((B − S)/(N − |O|)) lorsque B ≥ S et que des prix manquent. Si S > B, toute extension qui préserve les prix déjà calculés est derrière V2 sur cet échantillon. Cette inégalité ne constitue pas un intervalle de confiance ni un résultat sur une nouvelle période. Elle ne s’applique pas à une recalibration qui modifierait les prix déjà connus.

## Sept masques et onze séances ultérieures

Chaque masque initial est recalibré indépendamment. Le portage partagé du protocole p2_shared_carry est conservé et doit être lu séparément. V2 choisit le profil sparse pour cinq strikes distincts et distributed pour les autres cas. L’état initial de chaque épisode est neuf. Aucun score commun n’est calculé entre les sept découpages qui se recouvrent.

Pour les deux épisodes temporels, la loi est recalibrée à l’ouverture des 7 octobre et 4 novembre 2026 avec cinq paires. La décomposition de la loi originale a une intensité 0,8 et une informativité nulle. Les composantes de Bass sont filtrées avec les forwards approchés des onze clôtures. Les taux et forwards de valorisation sont communs à V2 et au modèle à régimes. Les prix archivés servent exclusivement à contrôler la reproduction. La séance initiale est observée à 13 h 45, l’échéance expire à 13 h 30. L’horizon comporte 863 quarts d’heure. L’EDP de V2 travaille en temps normalisé avec 1 001 nœuds et deux pas par quart d’heure. La grille diffère de l’ancien contrôle en jours entiers. Les 878 prix proviennent de deux épisodes seulement. Aucune inférence sur 878 scénarios indépendants n’est justifiée.

## Inférence et reproductibilité

Le gain en pourcentage est 100 × (1 − RMSE V2 / RMSE référence). La cible est le milieu de la fourchette. La même séance est rééchantillonnée simultanément pour les deux modèles, tous strikes et toutes échéances admissibles ensemble. Chaque comparaison utilise 12 000 tirages par blocs circulaires de 10, 20 et 40 dates admissibles, graine 7761918. Les intervalles simples sont les centiles 2,5 et 97,5. Les intervalles de famille emploient les centiles 0,3125 et 99,6875 pour les huit comparaisons mensuelles à longueur donnée. La correction n’englobe pas les trois longueurs ensemble, ni les choix effectués pendant la recherche. Le critère de projection distributed a été ajusté après consultation d’un premier résultat de test V2. Les résultats restent exploratoires.

La commande `verify` contrôle les 1 312 carnets, les 2 624 sorties des tentatives de calibration, les valeurs effectivement reportées, les clés, les sélections et les moyennes normalisées. Elle recalcule les RMSE et les gains, vérifie les bornes et refait les intervalles par sommes cumulées. Elle ne recalcule pas chaque optimisation. L’option `bench` réalise ces optimisations.

## Chronométrage

Chaque mesure lance quatre nouveaux processus successifs et écrit dans des répertoires neufs. L’horloge monotone haute résolution du parent démarre avant le lancement du premier processus et s’arrête au retour du quatrième. Sont inclus les imports, l’initialisation du moteur, le chargement des données, la calibration complète, les contrôles internes, les processus auxiliaires, les rééchantillonnages et les exports. Les vérifications préalables de la machine et les rapprochements entre passages sont hors chronomètre. Les caches de fichiers du système et du pilote ne sont pas purgés. Les ajustements d’une répétition ne sont jamais utilisés pour estimer la suivante.

Les quatre phases correspondent à 1.0.0 en mode full, la recalibration des courbes, l’étude V2 complète et la comparaison à régimes. Le résultat `through_v2_s` additionne les trois premières phases. Le temps `wall_s` comprend l’ensemble des quatre phases. Les réimplémentations eSSVI et SANOS du premier patch ne font pas partie de ce protocole.

Les appels GPU sont suivis du rapatriement synchrone des résultats vers l’hôte. Le mode CUDA conserve sur CPU le code Python, les solveurs, les projections quadratiques, le calcul à régimes, les statistiques et la propagation tridiagonale C++. La volatilité implicite, la matrice des prix Black et les champs locaux sont les opérations natives qui peuvent être exécutées sur CUDA. Les compteurs concernent le processus principal de chaque phase. Ils détaillent les durées hôte et les tailles des tableaux, sans prétendre mesurer le seul temps des noyaux. Le contrôle interne du moteur CUDA appelle aussi une fois le champ C++ de référence.

Une paire valide exige les mêmes identifiants, cotations, provenances et prix V2 et à régimes à 0,00001 point près. Les contrôles portent sur les sorties de pricing de cette comparaison. Les paramètres intermédiaires et les résultats SVI peuvent fluctuer entre les deux moteurs. Le rapport principal est la médiane des rapports appariés temps CPU / temps CUDA. Le gain de temps est la médiane des quantités 100 × (1 − temps CUDA / temps CPU). Avec trois paires, les extrêmes restent descriptifs. Un facteur inférieur à 1 indique un ralentissement.
