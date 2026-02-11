import pickle
import json

data = pickle.load(open('data_dict.pkl', 'rb'))
symptoms = sorted(list(data['symptom_index'].keys()))

print(f"Total symptoms available: {len(symptoms)}\n")
print("First 50 symptoms:")
print("=" * 50)
for i, symptom in enumerate(symptoms[:50], 1):
    print(f"{i}. {symptom}")

print("\n" + "=" * 50)
print("\nLast 20 symptoms:")
print("=" * 50)
for i, symptom in enumerate(symptoms[-20:], len(symptoms) - 19):
    print(f"{i}. {symptom}")
