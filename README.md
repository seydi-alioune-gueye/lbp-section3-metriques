# Section 3 : comparaison de distances

## Consigne

Reprendre la classification avec plus d'images, comparer six distances (SAD,
SSD, corrélation, Chi-carré, intersection, Bhattacharyya), tester la couleur
et, au choix, ajouter une distance.

## Méthode

- **500 images par classe** pour le training et 500 autres pour le test.
- **Choix d'interprétation :** les images sont tirées après un mélange à graine
  fixe (42), et non prises dans l'ordre des fichiers, pour mêler les deux
  caméras. Les données restent celles de la section 2 (places de parking).
- **Couleur :** un histogramme LBP par canal (B, V, R), mis bout à bout
  (768 valeurs).
- **Corrélation et intersection** mesurent une ressemblance : leur signe est
  inversé pour que la plus petite valeur désigne toujours le plus proche voisin.
- **Distance ajoutée :** Canberra, `somme des |a_i - b_i| / (a_i + b_i)`.

## Lancer

```text
LBP.exe [dossier_des_images]    (par défaut : C:/CNRPark)
```

Le programme affiche le tableau et l'enregistre dans `resultats.csv`.

## Résultats (Release x64, Core Ultra 7 256V, 16 Go de RAM)

| Image | Distance | Reconnaissance | Précision | Rappel | Temps |
|---|---|---|---|---|---|
| Gris | SAD | 97,2 % | 96,8 % | 97,6 % | 0,11 s |
| Gris | SSD | 95,3 % | 94,7 % | 96,0 % | 0,12 s |
| Gris | Corrélation | 96,1 % | 95,1 % | 97,2 % | 0,21 s |
| Gris | Chi-carré | 97,1 % | 96,3 % | 98,0 % | 0,20 s |
| Gris | Intersection | 97,2 % | 96,8 % | 97,6 % | 0,11 s |
| Gris | Bhattacharyya | 97,1 % | 96,1 % | 98,2 % | 0,27 s |
| Gris | Canberra | 88,2 % | 87,5 % | 89,2 % | 0,28 s |
| Couleur | SAD | 97,4 % | 97,2 % | 97,6 % | 0,35 s |
| Couleur | SSD | 95,6 % | 95,2 % | 96,0 % | 0,38 s |
| Couleur | Corrélation | 96,1 % | 95,5 % | 96,8 % | 0,45 s |
| Couleur | Chi-carré | 97,0 % | 96,1 % | 98,0 % | 0,43 s |
| Couleur | Intersection | 97,4 % | 97,2 % | 97,6 % | 0,21 s |
| Couleur | Bhattacharyya | 97,3 % | 96,1 % | 98,6 % | 0,62 s |
| Couleur | Canberra | 92,6 % | 92,6 % | 92,6 % | 0,86 s |

Les temps mesurent uniquement les comparaisons (un million par ligne), pas la
lecture des images ni le calcul du LBP.

![Taux de reconnaissance par distance](images/comparaison.png)

Sortie du programme :

![Sortie console](images/capture_console.png)

## Analyse

- SAD et intersection donnent les mêmes résultats : tous les histogrammes ont
  la même somme (images de même taille), donc
  `intersection = somme - SAD / 2`, et le classement des voisins est identique.
- La couleur apporte au mieux 0,2 point pour les meilleures distances, avec un
  descripteur trois fois plus grand.
- Canberra donne le même poids relatif aux motifs rares qu'aux motifs
  fréquents, ce qui explique probablement ses moins bons résultats.
- Comme en section 2, training et test viennent des mêmes caméras : les scores
  sont probablement optimistes.

## Environnement

- Windows 11, Visual Studio Community 2026 (C++), OpenCV 4.14.0
- Intel Core Ultra 7 256V, 16 Go de RAM

## Compiler un programme

1. Créer un projet « Application console » C++ et remplacer son code par le
   `main.cpp` de la section voulue.
2. Dans les propriétés du projet (plateforme x64), en supposant OpenCV extrait dans `C:\opencv` :

| Réglage | Valeur |
|---|---|
| C/C++ → Général → Autres répertoires Include | `C:\opencv\build\include` |
| Éditeur de liens → Général → Répertoires de bibliothèques | `C:\opencv\build\x64\vc16\lib` |
| Éditeur de liens → Entrée → Dépendances (Debug) | `opencv_world4140d.lib` |
| Éditeur de liens → Entrée → Dépendances (Release) | `opencv_world4140.lib` |
| Débogage → Environnement | `PATH=C:\opencv\build\x64\vc16\bin;%PATH%` |

3. Lancer avec `Ctrl+F5`.

## Données

Le jeu complet n'est pas inclus : télécharger [CNRPark-Patches-150x150](http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip) et l'extraire dans `C:\CNRPark`.

## Autres sections

- [lbp-section1-descripteur](https://github.com/seydi-alioune-gueye/lbp-section1-descripteur)
- [lbp-section2-classification](https://github.com/seydi-alioune-gueye/lbp-section2-classification)
- [Section 4](https://github.com/seydi-alioune-gueye/lbp-section4-multiechelle)
- [Section 5](https://github.com/seydi-alioune-gueye/lbp-section5-augmentation)
- [Section 6](https://github.com/seydi-alioune-gueye/lbp-section6-multivues)
- [Deep learning (Keras)](https://github.com/seydi-alioune-gueye/lbp-section8-deeplearning)
