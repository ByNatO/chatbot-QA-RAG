import os
import json

def create_sample_data():
    sample = [
        {
            "product_name": "iPhone 15 Pro",
            "category": "QA_Cell_Phones_and_Accessories",
            "question": "Quelle est l'autonomie de la batterie?",
            "answer": "23 heures en lecture vidéo",
            "review": "Excellente batterie",
            "specifications": "6.1 pouces, A17 Pro",
            "price": 999,
            "rating": 4.8
        },
        {
            "product_name": "Samsung Galaxy S24 Ultra",
            "category": "QA_Cell_Phones_and_Accessories",
            "question": "Le S-Pen est-il inclus?",
            "answer": "Oui, inclus",
            "review": "Très bon appareil",
            "specifications": "6.8 pouces, Snapdragon 8 Gen 3",
            "price": 1299,
            "rating": 4.9
        }
    ]
    os.makedirs("data/raw", exist_ok=True)
    with open("data/raw/qa_mobile_accessories.json", "w", encoding="utf-8") as f:
        json.dump(sample, f, indent=2, ensure_ascii=False)
    print(" Exemple de données créé dans data/raw/qa_mobile_accessories.json")

def main():
    print("Initialisation du projet...")
    dirs = ["data/raw", "data/processed", "models", "src"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Créé : {d}/")

    if not os.path.exists("data/raw/qa_mobile_accessories.json"):
        create_sample_data()
    else:
        print(" Fichier de données déjà présent.")

    print("\n Initialisation terminée.")
    print("Vous pouvez maintenant lancer l'application : streamlit run app.py")

if __name__ == "__main__":
    main()