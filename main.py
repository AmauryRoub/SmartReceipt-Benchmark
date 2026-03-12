import os
import json
import pandas as pd
from dotenv import load_dotenv
from src.extractors import RegexTesseractExtractor, LLMVisionExtractor
from src.evaluator import BenchmarkEvaluator

# Charger les variables d'environnement (.env)
load_dotenv()

def main():
    print("Démarrage du SmartReceipt Benchmark...\n")
    
    # 1. Charger la vérité terrain
    with open('data/ground_truth.json', 'r') as f:
        ground_truth = json.load(f)
        
    evaluator = BenchmarkEvaluator(ground_truth)
    
    # 2. Initialiser les extracteurs
    extractors = [
        RegexTesseractExtractor(),
        LLMVisionExtractor()
    ]
    
    image_dir = 'data/receipts/'
    results = []

    # 3. Lancer le benchmark sur chaque image
    for filename in os.listdir(image_dir):
        if not filename.endswith(('.jpg', '.png', '.jpeg')):
            continue
            
        image_path = os.path.join(image_dir, filename)
        print(f"Traitement de l'image : {filename}...")
        
        for extractor in extractors:
            print(f"  -> Modèle : {extractor.name}")
            predictions = extractor.extract(image_path)
            metrics = evaluator.evaluate(predictions, filename)
            
            results.append({
                "Image": filename,
                "Model": extractor.name,
                "Accuracy (%)": round(metrics["accuracy"] * 100, 2),
                "Latency (s)": round(metrics["latency"], 2),
                "Cost ($)": metrics["cost"]
            })

    # 4. Afficher les résultats sous forme de DataFrame (Tableau propre)
    print("\n=== RÉSULTATS DU BENCHMARK ===")
    df = pd.DataFrame(results)
    
    # Agrégation des résultats par modèle
    summary = df.groupby("Model").agg({
        "Accuracy (%)": "mean",
        "Latency (s)": "mean",
        "Cost ($)": "sum"
    }).reset_index()
    
    print("\n--- Synthèse par modèle ---")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()