# SmartReceipt Benchmark

Ce projet est un pipeline d'évaluation (benchmark) comparant différentes approches d'Intelligence Artificielle pour l'extraction automatisée de données sur des justificatifs de frais (notes de frais, tickets de caisse).

Comparer les solutions d'OCR classiques aux récents Large Language Models (LLM) multimodaux.

## Objectifs du Benchmark
L'outil évalue les modèles sur 3 critères fondamentaux pour la production :
1. **Précision (Accuracy)** : Capacité à extraire la bonne date, le bon marchand et le bon montant total.
2. **Latence** : Temps de traitement par image.
3. **Coûts** : Estimation financière des appels API.

## Modèles comparés
- **Baseline (Tesseract OCR + Regex)** : Une approche classique, rapide et gratuite, mais rigide face à la diversité des formats.
- **LLM Vision (GPT-4o-mini)** : Approche multimodale "Zero-shot", coûteuse et plus lente, mais hautement adaptable.

## Installation

1. Cloner le repo :
   git clone https://github.com/ton-pseudo/smart-receipt-benchmark.git

2. Installer Tesseract-OCR sur votre machine (nécessaire pour la librairie pytesseract).

3. Installer les dépendances Python :
   pip install -r requirements.txt

4. Créer un fichier .env à la racine et ajouter votre clé API OpenAI :
   OPENAI_API_KEY=votre_cle_api

5. Lancer le benchmark :
   python main.py