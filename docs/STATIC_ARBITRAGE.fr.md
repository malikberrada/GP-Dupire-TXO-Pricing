# Volatilité locale, ordre convexe et stabilité de la projection

Cette note concerne la surface de vanilles de Better Dupire Regime 1.0.0 et sa variante optimisée. Les quatre premières sections sont en arithmétique exacte. La dernière décrit les vérifications de l'implémentation. Les hypothèses excluent les sauts de dividendes discrets, les taux aléatoires et les options américaines.

## 1. Cadre et prix par échéance

Soient un sous-jacent positif, un portage proportionnel déterministe, un forward $F_t>0$ et un facteur d'actualisation $D_t>0$. On représente le call européen par $C(t,K)=D_t F_t c(t,x)$ avec $x=K/F_t$. Sous la mesure de valorisation, $X_t=S_t/F_t$ doit être une martingale de moyenne un. La comparaison calendaire porte sur $c$ à $x$ constant. Une comparaison de prix actualisés à strike fixe peut changer de signe selon le portage.

À chaque maturité $T_j$, soit $A_j$ de support fini positif $a_{ji}$ et de probabilités $p_{ji}\geq 0$. Supposons

$$
\sum_i p_{ji} = \sum_i p_{ji} a_{ji} = 1,\qquad
0<h_1\le h_2\le\cdots\le h_J .
$$

Avec $Z$ gaussienne standard indépendante, $L_v=\exp(\sqrt v Z-v/2)$ a pour moyenne un. Posons $X_{T_j}\sim A_j L_{h_j^2}$. Pour $v>0$, la fonction $B(a,x,v)=\mathbb E[(a L_v-x)^+]$ vaut $a\Phi(d_1)-x\Phi(d_2)$, avec $d_1=\log(a/x)/\sqrt v+\sqrt v/2$ et $d_2=d_1-\sqrt v$. Par linéarité,

$$
c(T_j,x)=\sum_i p_{ji} B(a_{ji},x,h_j^2).
$$

Les résultats suivants valent aussi à toute date intermédiaire de la construction. Jensen et la positivité donnent $(1-x)^+\le c\le 1$. La parité est $c-p=1-x$ où $p$ désigne le put normalisé. Pour $x>0$, la dérivation donne

$$
c_x=-\sum_i p_i\Phi(d_{2i})\in[-1,0],\qquad
c_{xx}=\sum_i p_i\frac{\phi(d_{2i})}{x\sqrt v}>0 .
$$

Par conséquent $-D_t\le C_K\le0$ et $C_{KK}=D_t c_{xx}/F_t>0$. La limite en zéro vaut $D_tF_t$ et celle à l'infini est nulle par convergence dominée. Ce sont les contraintes des spreads verticaux, des papillons et des bornes de prix.

## 2. Pourquoi un nombre fini de contraintes suffit

Notons $u_j(x)=\mathbb E[(A_j-x)^+]$. Supposons que le support de $A_j$ soit inclus dans l'enveloppe des deux nœuds extrêmes de $A_{j+1}$. On impose $u_{j+1}\ge u_j$ aux nœuds du support de $A_{j+1}$. Sur un intervalle entre ces nœuds, $u_{j+1}$ est affine et $u_j$ est convexe. Cette dernière est donc en dessous de sa corde, elle-même en dessous de $u_{j+1}$. À gauche des deux supports, les deux fonctions valent $1-x$. À droite, elles valent zéro. Cela prouve la domination pour tout $x$. Une vérification équivalente, même sans emboîtement, consiste à tester l'union des deux supports car la différence est affine par morceaux sur cette union.

Les espérances sont égales. Les fonctions convexes sur l'intervalle compact des deux supports s'approchent par des fonctions convexes affines par morceaux, donc par une fonction affine plus une combinaison positive de calls. Ainsi $A_j\preceq_{\rm cx}A_{j+1}$. Pour un multiplicateur indépendant positif $L$, l'application $a\mapsto \mathbb E[\varphi(aL)]$ est convexe dès que $\varphi$ l'est et que les espérances existent. Pour $v'\ge v$, on a l'égalité en loi $L_{v'}=L_v L'_{v'-v}$ avec un facteur indépendant de moyenne un. La multiplication par le même bruit préserve l'ordre convexe. Ajouter le second bruit augmente la loi en ordre convexe par Jensen conditionnelle. La domination à chaque maturité en découle.

## 3. Interpolation et formule de Dupire

**Avant $T_1$.** Écrivons $u=t/T_1$, $m_i=1+\sqrt u(a_i-1)$, $v=h_1^2 u$. Pour $0\le u\le w\le 1$ et $w>0$, $m(u)$ est une combinaison convexe de la constante $1$ et de $m(w)$ avec poids $\sqrt{u/w}$ sur la seconde variable. Comme $\mathbb E[m(w)]=1$, deux applications de Jensen donnent $\mathbb E[\varphi(m(u))]\le\mathbb E[\varphi(m(w))]$. Le lissage croissant conserve cet ordre. La limite initiale est la masse en un.

Posons $g=x^2 c_{xx}>0$. Les identités $\partial_a B=\Phi(d_1)$ et $\partial_vB=x^2 B_{xx}/2$ entraînent

$$
\partial_t c = \frac{1}{T_1}\left(\frac{h_1^2 g}{2}+
  \frac{1}{2\sqrt u}\sum_i p_i(a_i-1)\Phi(d_{1i})\right).
$$

La somme est la covariance de $A_1$ et d'une fonction croissante de $A_1$. En prenant une copie indépendante $A'_1$, le double de cette covariance vaut $\mathbb E[(A_1-A'_1)(f(A_1)-f(A'_1))]\ge 0$. La dérivée est donc positive.

**Entre $T_j$ et $T_{j+1}$.** Posons $\alpha=(t-T_j)/\Delta T$, $v=(1-\alpha)h_j^2+\alpha h_{j+1}^2$, $c_i(v,x)=\mathbb E[B(A_i,x,v)]$. Le prix est $c=(1-\alpha)c_j(v,x)+\alpha c_{j+1}(v,x)$. En dérivant,

$$
\partial_t c=\frac{c_{j+1}(v,x)-c_j(v,x)}{\Delta T}+\frac{v'(t)}2 g \ \geq\ 0.
$$

Le premier terme vient de l'ordre convexe au même lissage et le second de $v'\ge0$. Le prix est continu aux nœuds. La condition calendaire est globale, même si la dérivée temporelle présente des sauts. La variance locale de la diffusion normalisée s'écrit, là où la formule s'applique,

$$
\sigma_{\rm loc}^2(t,F_t x)=\frac{2\,\partial_t c(t,x)}{x^2 c_{xx}(t,x)}\ge 0 .
$$

Elle peut s'annuler entre deux maturités. Aux nœuds on précise la dérivée latérale et à $t=0$ on utilise la condition initiale. En coordonnées de marché, les termes de portage sont déjà absorbés dans $F,D$. Les lois ont même moyenne et croissent en ordre convexe. Sur toute grille temporelle finie, le théorème de Strassen fournit des couplages martingales successifs, qui se recollent par conditionnement. La famille continue en temps est un peacock et admet également une réalisation martingale par le théorème de Kellerer. Ces résultats établissent la cohérence statique des vanilles. Ils ne prouvent ni une unique dynamique des trajectoires ni la bonne position d'une EDS forte pour toutes les extrapolations numériques. Les produits à barrière, la couverture et les signaux futurs exigent d'autres tests.

## 4. Projection et borne de stabilité conditionnelle

Avec les matrices du programme, notons $M$ la matrice Black pondérée, $y$ le vecteur de valeurs temps cibles pondérées du GP et $P$ l'ensemble des masses satisfaisant les contraintes linéaires. Pour des nœuds fixés qui encadrent un et englobent le support antérieur, $P$ est non vide. La loi à deux masses aux extrêmes de moyenne un domine toute loi antérieure par l'inégalité de la corde. $P$ est fermé dans le simplexe et donc compact. Le programme

$$
p(y)=\arg\min_{p\in P}\frac12\|Mp-y\|^2+\frac{\lambda}{2}\|p\|^2
$$

a une solution unique puisque $\lambda>0$. Pour deux cibles, additionnons les deux inégalités variationnelles d'optimalité en prenant chaque solution comme concurrente de l'autre. Avec $d=p(y)-p(y')$ et $e=y-y'$, on obtient

$$
\|Md\|^2+\lambda\|d\|^2\le\langle Md,e\rangle .
$$

D'où $\|Md\|\le\|e\|$ et, en complétant le carré, $\|d\|\le\|e\|/(2\sqrt{\lambda})$. Pour une ligne de prix $b$ tenue à l'écart, l'écart de prix normalisé est majoré par $\|b\|\|e\|/(2\sqrt\lambda)$. Il s'agit d'une conséquence élémentaire de la projection convexe régularisée. La borne se limite à une matrice, des poids, une loi antérieure et des contraintes fixés. En pratique certains de ces éléments dépendent des données. On ne peut pas en déduire une borne de stabilité de la chaîne entière ni une amélioration des prix hors échantillon.

## 5. Portée de la vérification

Pour trois strikes $K_-<K_0<K_+$, définissons $a=K_0-K_-$ et $b=K_+-K_0$. Si $s_-,s_+$ sont les pentes successives en prix, le contrôle de la corde vérifie indépendamment l'identité

$$
C_0-\frac{bC_-+aC_+}{a+b}=-\frac{ab}{a+b}(s_+-s_-).
$$

Un triplet est compté si $s_+-s_-<-10^{-10}$. Le seuil porte sur les pentes. Les puts sont convertis par $C=P+D(F-K)$, puis les strikes masqués sont triés par date, protocole et durée. On compte les triplets consécutifs parmi les strikes masqués, avec recouvrement. Les fourchettes n'entrent pas dans ce test de forme. Le nombre de défauts du modèle ne dénombre donc pas les arbitrages exécutables en bourse.

L'implémentation de base ignore des contraintes numériquement minuscules, tronque des masses négatives d'arrondi et rétablit la moyenne. L'audit relit les poids effectivement exportés, recalcule chaque prix et vérifie l'union des supports. Les vérifications en double précision à $10^{-10}$ près ne sont pas des certificats rationnels. Le test de convexité seul ne suffirait pas à démontrer la cohérence sur un continuum de strikes. Lorsque la densité est trop faible, le code peut renvoyer NaN pour la volatilité ponctuelle. La preuve sur les prix ne valide pas les prolongements dans les ailes ni une volatilité locale identifiable à partir de cinq strikes.

## Références

- Strassen, V. (1965). *The existence of probability measures with given marginals*. Annals of Mathematical Statistics, 36, 423–439.
- Kellerer, H. G. (1972). *Markov-Komposition und eine Anwendung auf Martingale*. Mathematische Annalen, 198, 99–122.
- Buehler, Horvath, Kratsios, Limmer et Saqur. [SANOS, v4](https://arxiv.org/pdf/2601.11209v4), notamment les équations (1), (2) et la section 4.2. La structure des lois discrètes lissées et leur interpolation entre échéances ont un antécédent direct.
