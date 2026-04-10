import numpy as np
import pandas as pd
from collections import Counter
from math import sqrt
from sklearn.model_selection import train_test_split

# ---------------- Distance Functions ----------------
def euclidean(p1, p2):
    return sqrt(np.sum((p1 - p2) ** 2))

def manhattan(p1, p2):
    return np.sum(np.abs(p1 - p2))

def chebyshev(p1, p2):
    return np.max(np.abs(p1 - p2))

# ---------------- Normalization ----------------
def normalize(df):
    return (df - df.min()) / (df.max() - df.min())

# ---------------- KNN ----------------
def knn_predict(X_train, y_train, x_test, k, dist_func, weighted, show_steps):
    distances = []

    if show_steps:
        print("\n--- STEP 1: DISTANCE CALCULATION ---")

    for i in range(len(X_train)):
        d = dist_func(X_train[i], x_test)
        distances.append((d, int(y_train[i])))
        if show_steps:
            print(f"Train {i+1} → Distance={d:.4f}, Class={int(y_train[i])}")

    distances.sort(key=lambda x: x[0])
    neighbors = distances[:k]

    if show_steps:
        print(f"\n--- STEP 2: {k} NEAREST NEIGHBORS ---")
        for d, c in neighbors:
            print(f"Distance={d:.4f}, Class={c}")
        print("\n--- STEP 3: VOTING ---")

    # ----------- FIXED SECTION -----------
    if weighted:
        votes = {}
        for d, c in neighbors:
            w = 1 / (d**2 + 1e-9)   # 1 / D^2 formula
            votes[c] = votes.get(c, 0) + w

        if show_steps:
            print("Weighted Votes (1/D^2):", votes)

        prediction = max(votes, key=votes.get)

    else:
        labels = [c for _, c in neighbors]
        vote_count = Counter(labels)

        if show_steps:
            print("Vote Count:", dict(vote_count))

        prediction = vote_count.most_common(1)[0][0]
    # ----------- END FIX -----------

    if show_steps:
        print("\nPredicted Class:", prediction)

    return prediction

# ---------------- Evaluation ----------------
def evaluate_binary(y_true, y_pred):
    TP = FP = FN = TN = 0
    for yt, yp in zip(y_true, y_pred):
        yt, yp = int(yt), int(yp)
        if yt == 1 and yp == 1: TP += 1
        elif yt == 0 and yp == 1: FP += 1
        elif yt == 1 and yp == 0: FN += 1
        else: TN += 1

    print("\n--- CONFUSION MATRIX ---")
    print("TP:", TP, "FP:", FP)
    print("FN:", FN, "TN:", TN)

    acc = (TP + TN) / (TP + TN + FP + FN + 1e-9)
    prec = TP / (TP + FP + 1e-9)
    rec = TP / (TP + FN + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    print("\n--- METRICS ---")
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1 Score :", f1)
# ---------- DEFAULT CONFIGURATION ----------
dist_func = euclidean      # default distance
weighted = False           # default KNN type

# ===================== MAIN LOOP =====================
while True:
    print("\n====== KNN MENU ======")
    print("1. Manual Dataset")
    print("2. CSV Dataset")
    print("3. Configure Distance & KNN Method")
    print("4. Exit")

    choice = int(input("Enter choice: "))

    if choice == 4:
        print("Program terminated.")
        break

    # ---------- CONFIGURATION ----------
    if choice == 3:
        print("\nChoose Distance Metric")
        print("1. Euclidean")
        print("2. Manhattan")
        print("3. Chebyshev")
        d = int(input("Choice: "))
        dist_func = {1: euclidean, 2: manhattan, 3: chebyshev}[d]

        weighted = int(input("Weighted KNN? (1=No, 2=Yes): ")) == 2
        print("✔ Configuration updated")
        continue

    # ---------- MANUAL ----------
    if choice == 1:
        n = int(input("Observations: "))
        m = int(input("Attributes: "))

        X, y = [], []
        for i in range(n):
            X.append(list(map(float, input(f"Obs {i+1} attributes: ").split())))
            y.append(int(input("Class (0/1): ")))

        X, y = np.array(X), np.array(y)
        k = int(input("k value (odd): "))
        test = np.array(list(map(float, input("Test point: ").split())))
        knn_predict(X, y, test, k, dist_func, weighted, True)

    # ---------- CSV ----------
    if choice == 2:
        df = pd.read_csv(input("CSV file path: "))
        class_col = input("Class column name: ")

        print("\nTotal attributes:", len(df.columns) - 1)
        print("Enter attribute numbers (1-based, comma-separated)")
        print("Example: 1,5,7,6,43")

        idx = [int(i) - 1 for i in input("Attributes: ").split(',')]
        feature_cols = df.drop(columns=[class_col]).columns[idx]

        df = df[list(feature_cols) + [class_col]]

        if input("Normalize? (y/n): ").lower() == 'y':
            df[feature_cols] = normalize(df[feature_cols])

        train_percent = int(input("Training % (70–80): "))
        k = int(0.1 * train_percent) | 1

        X = df[feature_cols].values
        y = df[class_col].values

        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=(100 - train_percent)/100, shuffle=True
        )

        ypred = [knn_predict(Xtr, ytr, x, k, dist_func, weighted, False) for x in Xte]
        evaluate_binary(yte, ypred)
