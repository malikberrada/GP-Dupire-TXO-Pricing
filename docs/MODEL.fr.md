# Du smile à une diffusion locale

Cette version compare des prix de vanilles européennes en points d'indice. La RMSE principale est calculée sur les milieux de fourchette des contrats masqués, sans pondération de liquidité dans le score. Les prix ultérieurs utilisent le forward observé à la date du prix. Prévoir ce forward serait une autre expérience.

## 1. Information utilisable

Le papier [Berrada, SSRN 7761918](https://doi.org/10.2139/ssrn.7761918) distingue les bornes accessibles à une loi terminale, le prix d'une loi choisie et l'incertitude sur la dynamique conditionnelle. Le rejeu de son tableau 3 utilise les prix archivés du modèle à régimes, du Bass apparié et de la diffusion lisse. Les RMSE de prix sont recalculées directement sur les lignes du supplément. La RMSE de couverture publiée sur 518 observations est une mesure différente.

Le 7 octobre 2026, les dix jambes aux strikes 48 800, 49 300, 49 800, 50 400 et 50 800 déterminent les entrées principales. Le portage de `five_train_only` provient des cinq paires du rejeu, avec D = 0,99875 et F = 49 777,7847309. Les valeurs des 90 paires restantes sont masquées. `p2_shared_carry` utilise le portage partagé d'origine et reste descriptif. Les cinq découpages distribués, avec 19 strikes visibles sur 95, se recouvrent. Il serait incorrect de les traiter comme cinq dates.

Les deux épisodes ultérieurs reprennent les forward proxies, décotes, dates et strikes du supplément. Les seules cotations utilisées pour ajuster le nouveau modèle dans chaque épisode sont celles des cinq paires initiales, à neuf jours de l'échéance. Les cotations du 4 novembre sont masquées hors des dix jambes spécifiées par l'auteur. Aucune observation ultérieure de smile n'entre dans la filtration. Les retours et le signal restent distincts. Dans le scénario synthétique du papier, le modèle complet connaît le mécanisme générateur et atteint déjà zéro erreur. Une RMSE strictement moindre y est impossible.

## 2. Construction d'un prix

À maturité $T$, le forward vaut $F$, le facteur d'actualisation vaut $D$ et $x=K/F$. Le call normalisé est $c=C/(DF)$. Le modèle travaille sur la valeur temps. Pour chaque ligne, on retire l'intrinsèque actualisé et on divise par $DF$. À strike identique la moyenne des valeurs temps des deux jambes est pondérée par l'inverse du carré de la demi-fourchette, avec plancher de 0,5 point. Les entrées sans volatilité implicite exploitable sont exclues de l'ajustement. Trois strikes distincts au minimum sont nécessaires.

### Estimation du smile

On note $s$ l'écart type total implicite et $s_0$ son interpolation linéaire en log-moneyness à zéro. On pose $z=\log(x)/s_0$ et $r=\sqrt{1+z^2}$. Une régression de $\log(s/s_0)$ sur les colonnes $z,r-1,z(1-1/r),1-1/r$ fournit une forme par carnet historique. Les coefficients font l'objet d'une régularisation puis d'une winsorisation marginale aux quantiles 2,5 et 97,5 %. Quatre groupes croisent le seuil de 30 jours et celui de 20 % de volatilité annualisée. Des poids logistiques lissent les transitions entre groupes selon les informations visibles. Ces groupes empiriques sont distincts des deux états du filtre dynamique.

Soient $B$ la matrice des quatre colonnes et $(\mu,\Sigma)$ les moments des coefficients interpolés. Le processus gaussien a pour moyenne $B\mu$ et covariance

$$K(z,z')=0.035^2+B(z)\Sigma B(z')^\top
+A^2(1+u+u^2/3)e^{-u},\qquad u=\sqrt{5}|z-z'|/\ell.$$

Le terme diagonal de bruit est proportionnel au carré de la demi-fourchette convertie en incertitude sur le logarithme de $s$ par le véga. La formule de conditionnement est $\hat m_*=m_*+K_{*o}(K_{oo}+\Lambda)^{-1}(y_o-m_o)$. Le calcul utilise Cholesky. Les corrections du log-smile sont limitées à [−0,7, 0,95]. Les prix obtenus par Black sur cette étape seule sont identifiés par `GP_raw`.

### Projection sur des lois compatibles

À chaque échéance on cherche $p_i\ge0$ de somme 1 et $\sum_i p_i a_i=1$. Les $a_i$ sont des niveaux relatifs positifs autour de 1. Sachant $i$, la variable terminale normalisée vaut

$$X=a_i\exp(hZ-h^2/2),\qquad Z\sim N(0,1).$$

Il s'agit de 75 composantes dans les calibrations usuelles. Les prix sont une combinaison linéaire de prix Black de forwards $a_i$. Le programme quadratique minimise l'écart pondéré au smile conditionné, évalué sur 101 points en $z$ de −5 à 5 et aux strikes visibles, plus $\lambda\|p\|^2$. Les prix normalisés sont divisés par $s_0$. Les poids avant mise au carré sont $\max(0.065,\exp[-(\log(x)/s)^2/2])^{-0.4}$. Un terme de régularisation et une largeur $h$ pilotent le lissage. L'adéquation à chaque bid–ask est contrôlée a posteriori. Elle ne constitue pas une contrainte dure.

La distribution discrète de chaque nouvelle échéance doit dominer la précédente en ordre convexe. Les prix de calls discrets sont linéaires par morceaux. Sur chaque intervalle entre deux nouveaux nœuds, le prix discret précédent est convexe. Imposer sa domination aux nouveaux nœuds suffit puisque le support discret s'étend pour englober le précédent. Les moyennes sont égales. Une vérification supplémentaire utilise l'union des supports. La volatilité totale de lissage $h$ ne décroît pas, ce qui préserve l'ordre convexe par multiplication indépendante de moyenne 1.

### Volatilité locale analytique

Aux temps précédant la première échéance $T_1$, on prend $u=t/T_1$, les moyennes $m_i=1+(a_i-1)\sqrt u$ et l'écart type total $h\sqrt u$. L'expansion centrée puis le lissage lognormal croissant augmentent la loi en ordre convexe. Avec $d_{1i}=\log(m_i/x)/(h\sqrt u)+h\sqrt u/2$, $d_{2i}=d_{1i}-h\sqrt u$ et $\phi,\Phi$ la densité et la fonction de répartition gaussiennes,

$$g=x^2c_{xx}=\sum_i p_i x\phi(d_{2i})/(h\sqrt u),\qquad
b=\sum_i p_i(a_i-1)\Phi(d_{1i})/(2\sqrt u).$$

$$\sigma_{\rm loc}^2(t,xF_t)=(h^2+2b/g)/T_1.$$

L'implémentation utilise aussi la forme put dans l'aile gauche pour limiter l'annulation numérique. Entre deux maturités, $h^2$ est interpolée linéairement et les deux lois discrètes sont mélangées linéairement. Si $c_L,c_R$ sont leurs prix au même lissage courant, alors

$$\partial_t c=(c_R-c_L)/(T_R-T_L)+\tfrac12\,\partial_t(h^2)g,\qquad
\sigma_{\rm loc}^2=2\partial_t c/g.$$

Le signe du premier terme découle de l'ordre convexe. Les taux et dividendes sont déterministes par construction via $D(t)$ et $F(t)$ interpolés en logarithmes. Les dérivées temporelles peuvent sauter aux nœuds. Les densités inférieures au seuil numérique ne justifient pas une valeur locale ponctuelle fiable. Le calcul direct retourne NaN lorsque $g\le10^{-24}$. La simulation conditionnelle prolonge les valeurs fiables par interpolation et extension constante des extrémités lorsque $g\le10^{-13}$. Le comptage est dans `roundtrip.json`.

## 3. Réévaluation conditionnelle

La loi initiale se scinde en deux lois discrètes de même moyenne. Avec $z_i=(a_i-1)/s_0$, la probabilité de stress associée à chaque composante est $q_i=\mathrm{logistique}(v_0+v_1z_i+2.5|z_i|)$. On résout $\sum p_iq_i=1/2$ et $\sum p_iq_i z_i=0$. Les masses conditionnelles sont $2p_iq_i$ et $2p_i(1-q_i)$. Les moyennes valent 1 et les vanilles initiales sont conservées par le mélange équiprobable. La force de 2,5 est un choix de construction, sans estimation sur les deux épisodes.

Chaque branche a sa propre diffusion locale. Pour propager les calls conditionnels, on résout l'EDP de Dupire à partir de l'intrinsèque au forward alors observé, dans les coordonnées du forward initial. Sur la grille uniforme de strike, les deux premiers pas sont implicites, les autres utilisent Crank–Nicolson. Les bords restent intrinsèques. Le filtre bayésien utilise la densité transitoire extraite de la dérivée seconde des calls de chaque branche sur l'intervalle écoulé. Une vraisemblance de signal supplémentaire peut être fournie si elle est conditionnelle aux forwards déjà utilisés. Une valeur 1 est neutre. L'état caché reste fixe dans cette construction. Le modèle filtré n'est donc plus une diffusion en spot seul. La cohérence d'un signal réel exige un modèle explicite de sa vraisemblance.

Le doublement de 1 001 à 2 001 nœuds et de 16 à 32 pas par jour fait passer la RMSE des 878 prix de 282,341 à 282,338 pour la diffusion locale et de 289,691 à 289,711 pour le filtre. Le taux dans le spread du filtre passe de 169 à 168 sur 878. Les écarts faibles entre la diffusion locale et Bass doivent être interprétés avec prudence.

## 4. Optimisation et tests mensuels

Les 499 017 lignes TXO/TX de 2018 au 22 décembre 2026 sont des cotations filtrées en amont. Voir [l'attribution](../DATA_NOTICE.md). Le forward est le milieu du futur TX de même échéance. Faute de courbe monétaire jointe, la décote commune est $\exp(-0.0125T)$ en ACT/365. Il s'agit d'une hypothèse constante. Une substitution par une courbe à date modifierait les scores. Le comptage des échéances utilise le calendrier de l'archive.

Les filtres conservent une seule jambe hors de la monnaie par strike, durée de 4 à 95 jours, $0.73<K/F<1.30$, bid strictement positif, spread non croisé au plus égal à 20 % du milieu et milieu au moins égal à 2 points. Un carnet requiert au moins 15 strikes, de part et d'autre du forward. L'éligibilité et les positions dans le carnet dépendent de la disponibilité des cotes et des filtres de liquidité, y compris pour les cibles. C'est un test conditionnel sur cet univers observable. Les prix cibles restent exclus de l'estimation.

- **2018–2022**. Les 2 477 carnets retenus pour le modèle de forme ont une couverture suffisante autour du forward et une volatilité ATM annualisée entre 4 et 80 %.
- **2023–2024**. On sélectionne par RMSE sur les prix masqués, séparément pour chaque protocole, parmi 25 combinaisons. La grille croise deux facteurs de bruit, trois longueurs de corrélation, deux amplitudes et deux couples largeur–pénalité, auxquels s'ajoute une configuration de base. Les résultats complets sont dans `validation_distributed.csv` et `validation_sparse.csv`.
- **2025–2026**. On refait la calibration aux prix alors visibles avec les paramètres sélectionnés. Le premier et le dernier strike et un strike sur quatre restent visibles dans `distributed`. Les cinq strikes les plus proches de 98, 99, 100, 101 et 102 % du forward restent visibles dans `sparse`. Les indices doivent être distincts. Les cibles des deux protocoles se recouvrent. Les 32 674 et 38 300 erreurs ne sont donc pas additionnées.

| Paramètre | Répartis | Cinq proches |
|---|---:|---:|
| Facteur de bruit | 0,70 | 0,28 |
| Longueur de corrélation | 0,85 | 1,40 |
| Amplitude | 0,034 | 0,009 |
| Largeur relative | 0,225 | 0,135 |
| Pénalité sur les masses | 0,00025 | 0,000009 |

Les références par échéance utilisent le même forward, la même décote et les mêmes strikes visibles. Black-76 utilise le niveau ATM. PCHIP et la spline cubique naturelle sur les écarts types totaux extrapolent à plat. La tranche SSVI respecte les conditions suffisantes de butterfly. La version SVI à cinq paramètres borne les paramètres et impose un minimum positif de variance. Son extrapolation à cinq points peut être instable. `SVI_hist` ajoute une pénalité d'écart aux six valeurs de forme historiques avec le même a priori. La variante historique et le diagnostic `GP_raw` sont des contrôles complémentaires ajoutés après le premier rejeu. Aucun paramètre du modèle proposé n'a été modifié à partir de ces contrôles.

Andreasen–Huge est l'implémentation QuantLib 1.44.1, par échéance normalisée à forward et décote unitaires, grille de 500 points. Si son erreur de calibration dépasse 0,15 point, les variantes linéaire, call et constante par morceaux sont essayées. On retient l'erreur la plus faible sur les prix visibles. Cette comparaison porte sur ces implémentations et ce protocole particulier. Elle ne couvre pas tous les réglages possibles ni toutes les méthodes publiées. La projection peut exploiter le carnet visible plus court pour imposer l'ordre convexe. Les références par tranche sont indépendantes. Le modèle proposé et `SVI_hist` ont l'avantage d'une estimation historique préalable sur le marché TXO.

Le bootstrap circulaire rééchantillonne 3 000 fois des blocs de 20 dates éligibles en gardant ensemble toutes les erreurs d'une même séance. Le gain est $100(1-\mathrm{RMSE}_{modèle}/\mathrm{RMSE}_{référence})$. Les intervalles percentiles à 95 % sont appariés, sans correction de multiplicité et conditionnels aux réglages retenus. Les observations sur un même sous-jacent sont dépendantes. Le test est chronologique et rétrospectif, sans préenregistrement prospectif. L'écart en points augmente mécaniquement avec le niveau d'indice.

## 5. Bornes et limites

Pour l'exercice à 42 000, le programme linéaire vaut à portage fixé. Entre deux strikes, les payoffs sont affines. La masse de chaque intervalle peut être remplacée par une combinaison de ses extrémités. Au-delà du dernier strike, un premier moment excédentaire représente la queue non bornée. Si ce moment est positif avec masse finale nulle, la relaxation ne fournit pas de témoin atteignant l'extrême. Les indicateurs `*_witness` signalent ce cas. Ce sont des contrôles numériques. Les certificats rationnels du papier restent la référence pour les preuves exactes.

Une décision sur les ailes dépend du portage et du support. Les cinq paires ne déterminent pas la volatilité locale de façon unique. Plusieurs trajectoires compatibles avec les mêmes marges ont des prix de barrière différents. Les signaux publics, sauts, taux stochastiques, dividendes discrets, options américaines et dépendances multi-actifs demandent chacun des observations et une modélisation supplémentaires. Aucune promesse sur ces produits ou sur la couverture ne découle des RMSE observées.

## Lectures et références

- [Berrada, 2026, DOI 10.2139/ssrn.7761918](https://doi.org/10.2139/ssrn.7761918) pour la cible de réplication.
- [Brigo, Mercurio et Rapisarda, Lognormal-mixture dynamics and calibration to market volatility smiles](https://www.ma.imperial.ac.uk/~dbrigo/lognsmile.pdf) pour les dynamiques de mélange.
- [Gatheral et Jacquier, Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646) et [Corbetta et al., Robust calibration and arbitrage-free interpolation of SSVI slices](https://arxiv.org/abs/1804.04924) pour les références SVI et SSVI.
- [Andreasen et Huge, Volatility Interpolation](https://ssrn.com/abstract=1694972) et [interface QuantLib](https://github.com/lballabio/QuantLib/blob/master/ql/termstructures/volatility/equityfx/andreasenhugevolatilityinterpl.hpp) pour la calibration par EDP.
- [Pavlov, A Derivative-Free Fixed-Point Method for Local Volatility Calibration](https://ssrn.com/abstract=7589198) pour la distinction entre erreur de calibration, contrôle aller-retour et erreur sur prix masqués. Ses résultats de volatilité sur SPX ne sont pas directement comparables aux erreurs en points sur TXO.
