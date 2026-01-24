import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import random
import sys
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder

current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(os.path.dirname(current_dir), 'src')
sys.path.append(src_path)

from RandomForest import RandomForest
from ModifiedRandomForest import ModifiedRandomForest

plt.style.use('ggplot')

def load_and_preprocess_data(path, target_index, dataset_name="Data"):
    """
    Wczytuje dane bez nagłówka i operuje wyłącznie na indeksach kolumn.
    target_index: int (np. 0 dla pierwszej, -1 dla ostatniej kolumny)
    """
    print(f"--- Ładowanie zbioru: {dataset_name} ---")
    try:
        df = pd.read_csv(path, header=None)

        if target_index < 0:
            target_index = len(df.columns) + target_index
            
        df.columns = df.columns.astype(str)
        target_col_name = str(target_index)
        
        if target_col_name not in df.columns:
            print(f"BŁĄD: Indeks {target_index} poza zakresem liczby kolumn ({len(df.columns)})")
            return None, None, None

    except FileNotFoundError:
        print(f"BŁĄD: Nie znaleziono pliku {path}. Pominiecie zbioru.")
        return None, None, None

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique() > 10: 
                df[col] = pd.cut(df[col], bins=5, labels=False)

    df = df.astype(str)
    
    le = LabelEncoder()
    df[target_col_name] = le.fit_transform(df[target_col_name])
    
    # Lista atrybutów (wszystko poza targetem)
    feature_cols = [c for c in df.columns if c != target_col_name]
    
    return df, target_col_name, feature_cols

def introduce_noise(y, noise_level=0.0):
    """
    Wprowadza szum do etykiet poprzez losową zmianę wartości.
    """
    if noise_level == 0.0:
        return y
    
    y_noisy = y.copy()
    n_samples = len(y)
    n_noise = int(n_samples * noise_level)
    
    noise_indices = np.random.choice(n_samples, n_noise, replace=False)
    
    # Unikalne klasy
    classes = np.unique(y)
    
    for idx in noise_indices:
        current_label = y_noisy[idx]
        possible_labels = [c for c in classes if c != current_label]
        if possible_labels:
            y_noisy[idx] = np.random.choice(possible_labels)
            
    return y_noisy

# EKSPERYMENT 1: Porównanie Metryk (Tabela + Wykres) 
def experiment_1_metrics(df, target_col, feature_cols, dataset_name):
    print(f"\n[Eksperyment 1] Porównanie metryk dla {dataset_name}...")
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {'RF': {'acc': [], 'prec': [], 'rec': [], 'f1': []},
               'ModRF': {'acc': [], 'prec': [], 'rec': [], 'f1': []}}
    
    fold = 1
    for train_idx, test_idx in kf.split(df):
        train_data = df.iloc[train_idx].reset_index(drop=True)
        test_data = df.iloc[test_idx].reset_index(drop=True)
        
        # Klasyczny RF
        rf = RandomForest(number_of_trees=30, max_depth=5)
        rf.fit(train_data, target_col, feature_cols)
        preds_rf = rf.predict(test_data[feature_cols])
        
        # Zmodyfikowany RF
        mod_rf = ModifiedRandomForest(number_of_trees=30, max_depth=5, alpha=0.5)
        mod_rf.fit(train_data, target_col, feature_cols)
        preds_mod = mod_rf.predict(test_data[feature_cols])
        
        y_true = test_data[target_col].astype(int).values
        
        # Zbieranie metryk
        for name, preds in [('RF', preds_rf), ('ModRF', preds_mod)]:
             # Konwersja predykcji na int, jeśli trzeba
            p_int = [int(p) for p in preds]
            results[name]['acc'].append(accuracy_score(y_true, p_int))
            results[name]['prec'].append(precision_score(y_true, p_int, average='weighted', zero_division=0))
            results[name]['rec'].append(recall_score(y_true, p_int, average='weighted', zero_division=0))
            results[name]['f1'].append(f1_score(y_true, p_int, average='weighted', zero_division=0))
            
        print(f"  Fold {fold} zakończony.")
        fold += 1

    # Średnie wyniki
    summary = {}
    for model in ['RF', 'ModRF']:
        summary[model] = {k: np.mean(v) for k, v in results[model].items()}
    
    # Rysowanie wykresu
    metrics = ['acc', 'prec', 'rec', 'f1']
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, [summary['RF'][m] for m in metrics], width, label='Random Forest')
    rects2 = ax.bar(x + width/2, [summary['ModRF'][m] for m in metrics], width, label='Modified RF')
    
    ax.set_ylabel('Wartość')
    ax.set_title(f'Porównanie metryk - {dataset_name}')
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax.legend()
    
    plt.savefig(f'exp1_metrics_{dataset_name}.png')
    print(f"Zapisano wykres: exp1_metrics_{dataset_name}.png")
    return summary

# EKSPERYMENT 2: Zbieżność (Błąd vs Liczba drzew) 
def experiment_2_convergence(df, target_col, feature_cols, dataset_name):
    print(f"\n[Eksperyment 2] Analiza zbieżności dla {dataset_name}...")
    
    train_data, test_data = train_test_split(df, test_size=0.3, random_state=42)
    tree_counts = [1, 5, 10, 20, 30, 50]
    
    rf_errors = []
    mod_rf_errors = []
    
    y_true = test_data[target_col].astype(int).values
    
    for n_trees in tree_counts:
        # RF
        rf = RandomForest(number_of_trees=n_trees, max_depth=5)
        rf.fit(train_data, target_col, feature_cols)
        preds_rf = rf.predict(test_data[feature_cols])
        acc_rf = accuracy_score(y_true, [int(p) for p in preds_rf])
        rf_errors.append(1.0 - acc_rf)
        
        # ModRF
        mod = ModifiedRandomForest(number_of_trees=n_trees, max_depth=5, alpha=0.3)
        mod.fit(train_data, target_col, feature_cols)
        preds_mod = mod.predict(test_data[feature_cols])
        acc_mod = accuracy_score(y_true, [int(p) for p in preds_mod])
        mod_rf_errors.append(1.0 - acc_mod)
        
        print(f"  Drzew: {n_trees} -> RF err: {1-acc_rf:.3f}, ModRF err: {1-acc_mod:.3f}")
        
    plt.figure(figsize=(10, 6))
    plt.plot(tree_counts, rf_errors, 'o--', label='Standard RF')
    plt.plot(tree_counts, mod_rf_errors, 's-', label='Modified RF')
    plt.xlabel('Liczba drzew')
    plt.ylabel('Błąd klasyfikacji (1 - Accuracy)')
    plt.title(f'Analiza zbieżności - {dataset_name}')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'exp2_convergence_{dataset_name}.png')
    print(f"Zapisano wykres: exp2_convergence_{dataset_name}.png")

# EKSPERYMENT 3: Wpływ parametru Alpha 
def experiment_3_alpha(df, target_col, feature_cols, dataset_name):
    print(f"\n[Eksperyment 3] Analiza Alpha dla {dataset_name}...")
    
    train_data, test_data = train_test_split(df, test_size=0.3, random_state=42)
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    f1_scores = []
    
    y_true = test_data[target_col].astype(int).values
    
    for a in alphas:
        mod = ModifiedRandomForest(number_of_trees=15, max_depth=5, alpha=a)
        mod.fit(train_data, target_col, feature_cols)
        preds = mod.predict(test_data[feature_cols])
        score = f1_score(y_true, [int(p) for p in preds], average='weighted', zero_division=0)
        f1_scores.append(score)
        print(f"  Alpha: {a} -> F1: {score:.3f}")
        
    plt.figure(figsize=(10, 6))
    plt.plot(alphas, f1_scores, '*-', color='purple')
    plt.xlabel('Parametr Alpha')
    plt.ylabel('F1-Score')
    plt.title(f'Wpływ parametru Alpha - {dataset_name}')
    plt.grid(True)
    plt.savefig(f'exp3_alpha_{dataset_name}.png')
    print(f"Zapisano wykres: exp3_alpha_{dataset_name}.png")

# EKSPERYMENT 4: Analiza Czasu 
def experiment_4_time(df, target_col, feature_cols, dataset_name):
    print(f"\n[Eksperyment 4] Analiza czasu dla {dataset_name}...")
    
    train_data = df.sample(frac=0.8, random_state=42).reset_index(drop=True)
    tree_counts = [5, 15, 25]
    
    times_rf = []
    times_mod = []
    
    for n in tree_counts:
        # RF Time
        start = time.time()
        rf = RandomForest(number_of_trees=n, max_depth=4)
        rf.fit(train_data, target_col, feature_cols)
        times_rf.append(time.time() - start)
        
        # ModRF Time
        start = time.time()
        mod = ModifiedRandomForest(number_of_trees=n, max_depth=4, alpha=0.2)
        mod.fit(train_data, target_col, feature_cols)
        times_mod.append(time.time() - start)
        
        print(f"  N={n}: RF={times_rf[-1]:.2f}s, ModRF={times_mod[-1]:.2f}s")
        
    x = np.arange(len(tree_counts))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, times_rf, width, label='Standard RF')
    ax.bar(x + width/2, times_mod, width, label='Modified RF')
    
    ax.set_ylabel('Czas treningu [s]')
    ax.set_xlabel('Liczba drzew')
    ax.set_title(f'Porównanie czasu wykonania - {dataset_name}')
    ax.set_xticks(x)
    ax.set_xticklabels(tree_counts)
    ax.legend()
    
    plt.savefig(f'exp4_time_{dataset_name}.png')
    print(f"Zapisano wykres: exp4_time_{dataset_name}.png")

# EKSPERYMENT 5: Odporność na Szum 
def experiment_5_noise(df, target_col, feature_cols, dataset_name):
    print(f"\n[Eksperyment 5] Analiza szumu dla {dataset_name}...")
    
    # Podział na train/test - testowy pozostaje CZYSTY
    train_data_clean, test_data = train_test_split(df, test_size=0.3, random_state=42)
    y_test = test_data[target_col].astype(int).values
    
    noise_levels = [0.0, 0.1, 0.2, 0.3]
    acc_rf = []
    acc_mod = []
    
    for nl in noise_levels:
        # Kopiujemy dane treningowe i zaszumiamy Y
        train_noisy = train_data_clean.copy()
        
        # Pobieramy Y jako numpy array, wprowadzamy szum i przypisujemy z powrotem
        y_train_raw = train_noisy[target_col].astype(int).values
        y_train_noisy = introduce_noise(y_train_raw, noise_level=nl)
        train_noisy[target_col] = y_train_noisy
        
        # RF
        rf = RandomForest(number_of_trees=15, max_depth=5)
        rf.fit(train_noisy, target_col, feature_cols)
        p_rf = rf.predict(test_data[feature_cols])
        acc_rf.append(accuracy_score(y_test, [int(p) for p in p_rf]))
        
        # ModRF
        mod = ModifiedRandomForest(number_of_trees=15, max_depth=5, alpha=0.2)
        mod.fit(train_noisy, target_col, feature_cols)
        p_mod = mod.predict(test_data[feature_cols])
        acc_mod.append(accuracy_score(y_test, [int(p) for p in p_mod]))
        
        print(f"  Szum {int(nl*100)}%: RF Acc={acc_rf[-1]:.3f}, ModRF Acc={acc_mod[-1]:.3f}")

    plt.figure(figsize=(10, 6))
    plt.plot(noise_levels, acc_rf, 'o--', label='Standard RF')
    plt.plot(noise_levels, acc_mod, 's-', label='Modified RF')
    plt.xlabel('Poziom szumu w etykietach treningowych')
    plt.ylabel('Accuracy na czystym zbiorze testowym')
    plt.title(f'Odporność na szum - {dataset_name}')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'exp5_noise_{dataset_name}.png')
    print(f"Zapisano wykres: exp5_noise_{dataset_name}.png")


if __name__ == "__main__":
    # Konfiguracja zbiorów danych
    datasets_config = [
        {"path": "../datasets/cars/car.data", "target": -1, "name": "Car Evaluation"},
        {"path": "../datasets/mushroom/agaricus-lepiota.data", "target": 0, "name": "Mushroom"},
        {"path": "../datasets/breast-cancer/breast-cancer.data", "target": 0, "name": "Breast Cancer"} 
    ]
    
    if not datasets_config:
        print("Nie zdefiniowano ścieżek do plików CSV w `datasets_config`. Uzupełnij je w skrypcie.")
    
    for ds in datasets_config:
        df, target, feats = load_and_preprocess_data(ds["path"], ds["target"], ds["name"])
        
        if df is not None:
            experiment_1_metrics(df, target, feats, ds["name"])
            experiment_2_convergence(df, target, feats, ds["name"])
            experiment_3_alpha(df, target, feats, ds["name"])
            experiment_4_time(df, target, feats, ds["name"])
            experiment_5_noise(df, target, feats, ds["name"])