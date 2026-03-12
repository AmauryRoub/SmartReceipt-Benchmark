class BenchmarkEvaluator:
    def __init__(self, ground_truth):
        self.ground_truth = ground_truth

    def evaluate(self, predictions, image_filename):
        truth = self.ground_truth.get(image_filename, {})
        
        # Comparaison stricte pour l'exemple (on pourrait utiliser du fuzzy matching pour les strings)
        merchant_correct = str(predictions.get('merchant')).lower() == str(truth.get('merchant')).lower()
        date_correct = str(predictions.get('date')) == str(truth.get('date'))
        
        # Comparaison de floats avec une petite tolérance
        pred_amount = predictions.get('total_amount')
        truth_amount = truth.get('total_amount')
        amount_correct = False
        if pred_amount is not None and truth_amount is not None:
            amount_correct = abs(float(pred_amount) - float(truth_amount)) < 0.01

        # Calcul d'un score d'accuracy global sur 1 (3 champs = 33% chacun)
        score = sum([merchant_correct, date_correct, amount_correct]) / 3.0

        return {
            "accuracy": score,
            "latency": predictions.get("latency", 0),
            "cost": predictions.get("cost", 0)
        }