import joblib
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Laddar MNIST...")
mnist = fetch_openml("mnist_784", version=1, cache=True, as_frame=False)
X, y = mnist["data"], mnist["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
#Räknar ut medelvärdet och standardavvikelsen för träningsdata. Normaliserar träningsdata
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Extra Trees":         ExtraTreesClassifier(n_estimators=100, random_state=42),
}

for name, model in models.items():
    print(f"Tränar {name}...")
    model.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    print(f"  Accuracy: {acc:.4f}")

# Sparar Extra Trees — bästa modellen enligt notebook-jämförelsen
joblib.dump({"model": models["Extra Trees"], "scaler": scaler}, "model.joblib")
print("Modell sparad som model.joblib")
