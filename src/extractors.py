import pytesseract
from PIL import Image
import re
import base64
import json
import time
from openai import OpenAI
import os

class BaseExtractor:
    def extract(self, image_path):
        raise NotImplementedError

class RegexTesseractExtractor(BaseExtractor):
    """
    Méthode 1: Baseline avec OCR classique et Expressions Régulières.
    """
    def __init__(self):
        self.name = "Tesseract + Regex"
        
    def extract(self, image_path):
        start_time = time.time()
        
        # Extraction du texte brut avec Tesseract
        text = pytesseract.image_to_string(Image.open(image_path))
        
        # Regex basiques pour trouver un montant et une date
        amount_match = re.search(r'(\d+[\.,]\d{2})', text)
        date_match = re.search(r'(\d{2}/\d{2}/\d{4})', text)
        
        total_amount = float(amount_match.group(1).replace(',', '.')) if amount_match else None
        date = date_match.group(1) if date_match else None
        
        # Difficile d'extraire le marchand avec de simples regex, on le laisse vide pour prouver les limites
        merchant = None 

        latency = time.time() - start_time
        
        return {
            "merchant": merchant,
            "date": date,
            "total_amount": total_amount,
            "latency": latency,
            "cost": 0.0 # Gratuit
        }

class LLMVisionExtractor(BaseExtractor):
    """
    Méthode 2: Utilisation d'un LLM Multimodal (GPT-4o-mini).
    Très robuste, comprend le contexte, mais coûteux et plus lent.
    """
    def __init__(self):
        self.name = "GPT-4o-mini (Vision)"
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def encode_image(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def extract(self, image_path):
        start_time = time.time()
        base64_image = self.encode_image(image_path)

        prompt = """
        Tu es un expert en comptabilité. Analyse cette image de ticket de caisse et extrais les informations suivantes en format JSON strict :
        - merchant: Le nom du commerçant (string)
        - date: La date d'achat au format YYYY-MM-DD (string)
        - total_amount: Le montant total TTC (float)
        Ne renvoie QUE le JSON, rien d'autre.
        """

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                        ],
                    }
                ],
                response_format={ "type": "json_object" },
                max_tokens=300
            )
            
            latency = time.time() - start_time
            result_text = response.choices[0].message.content
            data = json.loads(result_text)
            
            # Estimation très basique du coût 
            cost = 0.005 

            return {
                "merchant": data.get("merchant"),
                "date": data.get("date"),
                "total_amount": data.get("total_amount"),
                "latency": latency,
                "cost": cost
            }
        except Exception as e:
            print(f"Erreur API LLM : {e}")
            return {"merchant": None, "date": None, "total_amount": None, "latency": time.time() - start_time, "cost": 0}