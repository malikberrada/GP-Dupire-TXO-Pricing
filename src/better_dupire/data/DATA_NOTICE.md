# Attribution des données de marché

Securities and Futures Bureau, Financial Supervisory Commission, Executive Yuan, Taiwan (R.O.C.) et Taiwan Futures Exchange (TAIFEX), millésimes 2018–2026.

- [Options daily trading information, jeu 11320](https://data.gov.tw/en/datasets/11320), options européennes TXO.
- [Futures daily trading market, jeu 11319](https://data.gov.tw/en/datasets/11319), futures TX de même échéance.

Securities and Futures Bureau, Financial Supervisory Commission, Executive Yuan, Taiwan (R.O.C.) et Taiwan Stock Exchange (TWSE), 2026.

- [Weighted Stock Price Index Historical Data, jeu 11755](https://data.gov.tw/en/datasets/11755), niveaux d'indice utilisés pour les forwards approchés des deux épisodes du rejeu.

Ces données publiques relèvent de l'[Open Government Data License, version 1.0](https://data.gov.tw/en/license). Le [texte officiel](https://data.gov.tw/license) autorise leur réutilisation et redistribution sous ses conditions. Conserver cette attribution dans toute copie ou œuvre dérivée. Les fournisseurs ne garantissent ni les transformations ni les résultats et ne leur apportent aucune approbation.

## Transformations et provenance

Les deux archives CSV compressées viennent des extractions de marché préparées pour [Better-ARIMA-TXO-Delta-Hedging](https://github.com/malikberrada/Better-ARIMA-TXO-Delta-Hedging) par Abdelmalik Berrada. Il s'agit de cotations bilatérales de la séance régulière, contrats mensuels, jointure avec le future, calendrier reconstruit et durée résiduelle. L'archive principale contient 487 280 lignes au 30 novembre 2026, celle de décembre en contient 11 737 au 22 décembre. Les données sources ont été filtrées avant leur intégration. Aucune garantie de simultanéité ou d'exécution des prix.

Les extraits des carnets hebdomadaires et les valeurs de comparaison proviennent du supplément de l'auteur de [Sharp Price Bounds for Index Puts from one Additional Wing Quote](https://doi.org/10.2139/ssrn.7761918), rejeu Windows windows-20261123T004757423667Z. Le fichier paper.csv conserve les sept découpages. Le fichier later.csv conserve les cotations ultérieures, les prix de référence et le portage approché, sans les colonnes de couverture. Le fichier nov.csv reprend uniquement les dix jambes de calibration du 4 novembre. Les données de marché sont distinctes des résultats scientifiques de l'auteur et du code.

Le manifeste embarqué donne les URL, millésimes et empreintes des sources archivées ainsi que celles des fichiers distribués. Les sources historiques ont été réutilisées depuis les archives de réplication de l'auteur. Les empreintes des réponses distantes retracent la collecte initiale. La commande doctor vérifie les fichiers embarqués localement.
