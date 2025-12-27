import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

# 1. Load your English Dataset
products = pd.read_csv('Proiect/GroceriesClassification/Dataset/products.csv')
aisles = pd.read_csv('Proiect/GroceriesClassification/Dataset/aisles.csv')
departments = pd.read_csv('Proiect/GroceriesClassification/Dataset/departments.csv')
df = products.merge(aisles, on='aisle_id').merge(departments, on='department_id')

# Labeling logic (same as before)
food_dept_ids = [1, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 19, 20]
df['is_food'] = df['department_id'].isin(food_dept_ids).astype(int)

# 2. Define a Custom Transformer for Scikit-Learn
# This wraps the Multilingual Model so it fits in a Sklearn Pipeline
class TextEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Converts list of strings into a matrix of 384-dimensional vectors
        return self.model.encode(X, show_progress_bar=True)

# 3. Create the Multilingual Pipeline
# We train on English, but the 'embedder' understands Romanian
multilingual_pipeline = Pipeline([
    ('embedder', TextEmbedder()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Hard Negatives: Non-food items often confused with food
ro_non_food = [
    "Balsam de rufe", "Balsam de par", "Detergent vase", "Detergent haine",
    "Sapun lichid", "Gel de dus", "Pasta de dinti", "Apa de gura",
    "Solutie geamuri", "Degresant bucatarie", "Inalbitor haine",
    "Servetele umede", "Hartie igienica", "Prosoape hartie",
    "Bureti de bucatarie", "Saci menajeri", "Folie de aluminiu",
    "Folie alimentara", "Lumanari parfumate", "Baterii alcaline",
    "Vopsea de oua", "Hrana pentru caini", "Hrana pentru pisici",
    "Nisip pisici", "Anticalcar masina de spalat"
]

# Standard Romanian Food: To keep the model balanced
ro_food = [
    "Paine alba feliata", "Lapte proaspat", "Oua de gaina", "Iaurt grecesc",
    "Branza telemea", "Cascaval afumat", "Salam de Sibiu", "Parizer pui",
    "Piept de pui", "Ceapa galbena", "Cartofi noi", "Mere rosii",
    "Ulei de floarea soarelui", "Faina alba 000", "Malai extra",
    "Orez bob rotund", "Zahar tos", "Cafea macinata", "Apa plata",
    "Bere blonda", "Vin rosu sec", "Biscuiti cu ovaz", "Ciocolata cu lapte",
    "Pufuleti cu sare", "Zacusca de vinete", "Miere de albine"
]

# Create the correction dataframe
corrections = pd.DataFrame({
    'product_name': ro_non_food + ro_food,
    'is_food': [0] * len(ro_non_food) + [1] * len(ro_food)
})

# Combine the English training data with the Romanian corrections
combined_train = pd.concat([df[['product_name', 'is_food']], corrections])

# 4. Train on English Data
# (Using a sample of 10k items for speed, but you can use the whole 50k)
train_sample = df.sample(10000, random_state=42)
# Assuming 'train_sample' is your English sample from products.csv
# Combine English and Romanian data
final_training_set = pd.concat([
    train_sample[['product_name', 'is_food']], 
    corrections
], ignore_index=True)

# Train the pipeline on the mixed dataset
print("Training on mixed English + Romanian dataset...")
multilingual_pipeline.fit(final_training_set['product_name'].values, final_training_set['is_food'].values)

# Save the updated model
joblib.dump(multilingual_pipeline, 'multilingual_grocery_model_v2.joblib')

# 5. The "Magic" Moment: Predict on Romanian list
ro_test_items = [
    "Paine feliata",      # Sliced Bread
    "Detergent de vase",  # Dish soap
    "Iaurt natural",      # Natural Yogurt
    "Baterii alcaline",   # Alkaline batteries
    "Salam de Sibiu"      # Romanian Salami
]

predictions = multilingual_pipeline.predict(ro_test_items)

print("\n--- Romanian Classification Results ---")
for item, pred in zip(ro_test_items, predictions):
    label = "FOOD" if pred == 1 else "NON-FOOD"
    print(f"{item:20} -> {label}")

# 6. Save the model
joblib.dump(multilingual_pipeline, 'multilingual_grocery_model.joblib')