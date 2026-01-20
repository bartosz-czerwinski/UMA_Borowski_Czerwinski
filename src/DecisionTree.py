import numpy as np
import pandas as pd
import math
from collections import Counter

class Node:
    """Klasa pomocnicza reprezentująca węzeł lub liść w drzewie."""
    def __init__(self, attribute=None, label=None, is_leaf=False):
        self.attribute = attribute  # Atrybut podziału
        self.children = {}          # Słownik: {wartość_atrybutu: Węzeł_Dziecko}
        self.label = label          # Klasa - tylko dla liści
        self.is_leaf = is_leaf      # Flaga czy to liść

class ID3DecisionTree:
    def __init__(self, max_depth=4):
        """
        max_depth: maksymalna głębia drzewa
        """
        self.root = None
        self.max_depth = max_depth

    def fit(self, data, target_col, feature_cols):
        """
        Funkcja inicjująca budowę drzewa.
        data: zbiór przykładów
        target_col: nazwa kolumny z klasami
        feature_cols: zbiór atrybutów
        """
        self.root = self._build_tree(data, target_col, feature_cols, depth=0)

    def _entropy(self, column):
        """
        Oblicza entropię całego zbioru.
        """

        if len(column) == 0:
            return 0.0
        counts = Counter(column)
        entropy = 0.0

        for count in counts.values():
            f_i = count / len(column)
            entropy -= f_i * math.log(f_i)

        return entropy

    def _info_gain(self, data, split_attribute_name, target_name):
        """
        Oblicza zdobycz informacyjną.
        """
        total_entropy = self._entropy(data[target_name])

        # Zbiór różnych wartości atrybutu d
        values = data[split_attribute_name].unique()

        weighted_entropy = 0.0
        total_len = len(data)

        for value in values:
            subset = data[data[split_attribute_name] == value]
            subset_len = len(subset)

            if subset_len == 0:
                continue

            weight = subset_len / total_len
            subset_entropy = self._entropy(subset[target_name])

            weighted_entropy += weight * subset_entropy

        info_gain = total_entropy - weighted_entropy
        return info_gain


    def _build_tree(self, U, Y_col, D, depth):
        """
        U: zbiór przykładów
        Y_col: nazwa kolumny klas
        D: lista dostępnych atrybutów
        """
        
        # Jeśli wszystkie przykłady mają tę samą klasę zwracamy liść z tą klasą
        unique_classes = U[Y_col].unique()
        if len(unique_classes) == 1:
            return Node(label=unique_classes[0], is_leaf=True)

        # Sprawdzenie warunków końcowych
        if len(D) == 0 or depth >= self.max_depth:
            most_common_class = U[Y_col].mode()[0]
            return Node(label=most_common_class, is_leaf=True)

        #Wybór atrybutu z największą zdobyczą informacyjną
        item_values = [self._info_gain(U, attr, Y_col) for attr in D]
        best_attribute_index = np.argmax(item_values)
        d = D[best_attribute_index]
        
        node = Node(attribute=d)

        # Iteracja po wartościach atrybutu d
        for d_j in U[d].unique():
            
            U_j = U[U[d] == d_j]

            if len(U_j) == 0:
                most_common_class = U[Y_col].mode()[0]
                node.children[d_j] = Node(label=most_common_class, is_leaf=True)
                continue
            
            new_D = [attr for attr in D if attr != d]
            
            subtree = self._build_tree(U_j, Y_col, new_D, depth + 1)
            
            node.children[d_j] = subtree
            
        return node

    def predict(self, sample, node=None):
        if node is None:
            node = self.root
        
        if node.is_leaf:
            return node.label
        
        val = sample.get(node.attribute)
        if val in node.children:
            return self.predict(sample, node.children[val])
        else:
            return None