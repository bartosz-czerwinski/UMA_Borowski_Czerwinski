import numpy as np
import pandas as pd
from collections import Counter
from DecisionTree import ID3DecisionTree


class RandomForest:

    def __init__(self, number_of_trees=25, max_depth=4):
        """
        number_of_trees: liczba drzew
        max_depth: maksymalna głębia drzewa
        """
        self.number_of_trees = number_of_trees
        self.max_depth = max_depth
        self.trees = []         
        self.D_b_list = [] 
        self.majority_Y = None

    def fit(self, U, Y, D):
        """
        Generuje drzewa decyzyjne.
        """

        self.D_b_list = []
        self.majority_Y = U[Y].mode()[0]

        self.trees = []

        n = len(U)
        D_size = len(D)
    
        D_b_size = int(np.floor(np.sqrt(D_size)))

        for b in range(1, self.number_of_trees + 1):
            # losowanie n elementów z U ze zwracaniem
            indices = np.random.choice(n, n, replace=True)
            U_b = U.iloc[indices]

            # losowanie k atrybutów z D bez zwracania
            feat_idx = np.random.choice(D_size, D_b_size, replace=False)
            D_b = [D[i] for i in feat_idx]

            # Budowa drzewa decyzyjnego
            f_b = ID3DecisionTree(max_depth=self.max_depth)
            f_b.fit(U_b, Y, D_b)

            self.trees.append(f_b)
            self.D_b_list.append(D_b)

        return self

    
    def predict_one(self, x):
        """
        Głosowanie drzew
        """

        C = []

        for f_b, D_b in zip(self.trees, self.D_b_list):
            # drzewo widzi tylko swoje atrybuty D_b
            x_sub = {d: x.get(d) for d in D_b}
            pred = f_b.predict(x_sub)

            if pred is not None:
                C.append(pred)

        if len(C) == 0:
            return self.majority_Y

        return Counter(C).most_common(1)[0][0]

    def predict(self, X):
        """
        Predykcja dla zbioru X
        """
        if isinstance(X, pd.DataFrame):
            return [self.predict_one(row) for row in X.to_dict(orient="records")]
        elif isinstance(X, list):
            return [self.predict_one(row) for row in X]
