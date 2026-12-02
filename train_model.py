import joblib
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Laddar MNIST...")
mnist = fetch_openml("mnist_784", version=1, cache=True, as_frame=False)
X, y = mnist["data"], mnist["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
#Räknar ut medelvärdet och standardavvikelsen för träningsdata. Normaliserar träningsdata
X_train_s = scaler.fit_transform(X_train)

print("Tränar Extra Trees...")
model = ExtraTreesClassifier(n_estimators=100, random_state=42)
model.fit(X_train_s, y_train)

#
joblib.dump({"model": model, "scaler": scaler}, "model.joblib")
print("Modell sparad som model.joblib")
