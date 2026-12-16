// Section 3 : comparaison de distances (LBP + plus proche voisin)
// Places libres (0) ou occupees (1), en niveaux de gris puis en couleur.
// Usage : LBP.exe [dossier_des_images]     (par defaut : C:/CNRPark)

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

const int N = 500;  // images par classe, pour training et pour test (250 si trop lent)

struct Exemple
{
    std::vector<float> gris;     // 256 valeurs
    std::vector<float> couleur;  // 3 x 256 valeurs (B, V, R mis bout a bout)
    int label;                   // 0 = libre, 1 = occupe
};

// Ajoute a "sortie" les 256 compteurs LBP d'un canal.
void ajouterLBP(const cv::Mat& canal, std::vector<float>& sortie)
{
    const int dl[8] = { -1, -1, -1,  0,  1,  1,  1,  0 };
    const int dc[8] = { -1,  0,  1,  1,  1,  0, -1, -1 };
    std::vector<float> histogramme(256, 0.f);

    for (int l = 1; l < canal.rows - 1; ++l)
        for (int c = 1; c < canal.cols - 1; ++c)
        {
            const uchar centre = canal.at<uchar>(l, c);
            int code = 0;
            for (int k = 0; k < 8; ++k)
                code = (code << 1) | (canal.at<uchar>(l + dl[k], c + dc[k]) > centre ? 1 : 0);
            histogramme[code] += 1.f;
        }
    sortie.insert(sortie.end(), histogramme.begin(), histogramme.end());
}

// Images rangees dans un sous-dossier "free" ou "busy", dans un ordre melange.
std::vector<std::string> listerImages(const std::string& racine, const std::string& classe)
{
    std::vector<cv::String> tous;
    cv::glob(racine + "/*.jpg", tous, true);

    std::vector<std::string> images;
    for (const auto& f : tous)
    {
        std::string chemin = f;
        std::replace(chemin.begin(), chemin.end(), '\\', '/');
        if (chemin.find("/" + classe + "/") != std::string::npos)
            images.push_back(chemin);
    }
    std::sort(images.begin(), images.end());
    std::mt19937 generateur(42);  // graine fixe : memes images a chaque fois
    std::shuffle(images.begin(), images.end(), generateur);
    return images;
}

bool ajouter(std::vector<Exemple>& jeu, const std::vector<std::string>& images, int debut, int label)
{
    for (int i = debut; i < debut + N; ++i)
    {
        const cv::Mat image = cv::imread(images[i], cv::IMREAD_COLOR);
        if (image.empty())
        {
            std::cerr << "Image illisible : " << images[i] << '\n';
            return false;
        }
        Exemple e;
        e.label = label;

        cv::Mat gris;
        cv::cvtColor(image, gris, cv::COLOR_BGR2GRAY);
        ajouterLBP(gris, e.gris);

        std::vector<cv::Mat> canaux;
        cv::split(image, canaux);
        for (const auto& canal : canaux) ajouterLBP(canal, e.couleur);

        jeu.push_back(e);
    }
    return true;
}

enum Metrique { SAD, SSD, CORRELATION, CHI2, INTERSECTION, BHATTACHARYYA, CANBERRA, NB };
const char* NOMS[NB] = { "SAD", "SSD", "Correlation", "Chi-carre",
                         "Intersection", "Bhattacharyya", "Canberra (ajout)" };

// Renvoie toujours une "distance" : plus c'est petit, plus on est proche.
double distance(const std::vector<float>& a, const std::vector<float>& b, Metrique m)
{
    const int n = static_cast<int>(a.size());
    if (m == SAD || m == SSD || m == CANBERRA)
    {
        double somme = 0;
        for (int i = 0; i < n; ++i)
        {
            const double d = std::abs(a[i] - b[i]);
            if (m == SAD) somme += d;
            else if (m == SSD) somme += d * d;
            else if (a[i] + b[i] > 0) somme += d / (a[i] + b[i]);
        }
        return somme;
    }

    const cv::Mat ha(1, n, CV_32F, const_cast<float*>(a.data()));
    const cv::Mat hb(1, n, CV_32F, const_cast<float*>(b.data()));
    switch (m)
    {
    // Correlation et intersection sont des ressemblances : on change le signe.
    case CORRELATION:  return -cv::compareHist(ha, hb, cv::HISTCMP_CORREL);
    case INTERSECTION: return -cv::compareHist(ha, hb, cv::HISTCMP_INTERSECT);
    case CHI2:         return cv::compareHist(ha, hb, cv::HISTCMP_CHISQR);
    default:           return cv::compareHist(ha, hb, cv::HISTCMP_BHATTACHARYYA);
    }
}

void evaluer(const std::vector<Exemple>& training, const std::vector<Exemple>& test,
             bool couleur, Metrique m, std::ofstream& csv)
{
    int confusion[2][2] = { { 0, 0 }, { 0, 0 } };  // [reel][predit]
    const auto debut = std::chrono::steady_clock::now();

    for (const auto& t : test)
    {
        double meilleur = 0;
        int predit = -1;
        for (const auto& e : training)
        {
            const double d = couleur ? distance(t.couleur, e.couleur, m)
                                     : distance(t.gris, e.gris, m);
            if (predit < 0 || d < meilleur)
            {
                meilleur = d;
                predit = e.label;
            }
        }
        ++confusion[t.label][predit];
    }

    const double secondes =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - debut).count();
    const int vn = confusion[0][0], fp = confusion[0][1];
    const int fn = confusion[1][0], vp = confusion[1][1];
    const double taux = 100.0 * (vp + vn) / test.size();
    const double precision = vp + fp > 0 ? 100.0 * vp / (vp + fp) : 0;
    const double rappel = vp + fn > 0 ? 100.0 * vp / (vp + fn) : 0;
    const char* image = couleur ? "couleur" : "gris";

    std::printf("%-8s %-17s %6.2f %%  %6.2f %%  %6.2f %%   %4d %4d %4d %4d  %7.2f s\n",
                image, NOMS[m], taux, precision, rappel, vn, fp, fn, vp, secondes);
    csv << image << ';' << NOMS[m] << ';' << taux << ';' << precision << ';' << rappel << ';'
        << vn << ';' << fp << ';' << fn << ';' << vp << ';' << secondes << '\n';
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/CNRPark";
    const std::vector<std::string> libres = listerImages(racine, "free");
    const std::vector<std::string> occupees = listerImages(racine, "busy");
    if (libres.size() < 2 * N || occupees.size() < 2 * N)
    {
        std::cerr << "Il faut au moins " << 2 * N << " images par classe dans " << racine << '\n';
        return 1;
    }

    std::vector<Exemple> training, test;
    if (!ajouter(training, libres, 0, 0) || !ajouter(training, occupees, 0, 1) ||
        !ajouter(test, libres, N, 0) || !ajouter(test, occupees, N, 1))
        return 1;
    std::cout << "Training : " << training.size() << " images, test : " << test.size() << " images\n\n";

    std::ofstream csv("resultats.csv");
    csv << "Image;Distance;Reconnaissance;Precision;Rappel;VN;FP;FN;VP;Temps_s\n";
    std::printf("Image    Distance           Taux     Precision Rappel      VN   FP   FN   VP    Temps\n");

    for (int couleur = 0; couleur < 2; ++couleur)
        for (int m = 0; m < NB; ++m)
            evaluer(training, test, couleur == 1, static_cast<Metrique>(m), csv);
    return 0;
}
