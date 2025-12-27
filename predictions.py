import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sentence_transformers import SentenceTransformer

# 1. CRITICAL: You must redefine (or import) the custom class used during training.
# Joblib needs this to understand how to reconstruct the 'embedder' step.
class TextEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return self.model.encode(X, show_progress_bar=False)

# 2. Load the model
print("Loading model... (this may take a few seconds to load the Transformer weights)")
model = joblib.load('multilingual_grocery_model_v2.joblib')

# 3. Use the model for predictions
# You can pass a mix of Romanian and English!
my_list = [
    "Ceapa rosie",          # Red Onion (RO)
    "Frozen Pizza",         # English
    "Sapun de maini",       # Hand soap (RO)
    "Detergent vase",       # Fabric softener (RO)
    "Bere artizanala",       # Craft beer (RO)
    "Sapun lichid",
    "Solutie curatare",
    "Vopsea oua",
    "Balsam",
    "Balsam rufe",
    "Balsam de rufe"
]

predictions = model.predict(my_list)
probs = model.predict_proba(my_list)
print(f"Food Probability: {probs}")

print("\n--- Predictions ---")
for item, pred in zip(my_list, predictions):
    category = "FOOD" if pred == 1 else "NON-FOOD"
    print(f"{item:20} -> {category}")