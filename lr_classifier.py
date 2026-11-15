import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class LRClassifier:
    def __init__(self):
        # dude idk what to put here yet
        pass
    
    def train_lr(self, X_train, y_train, X_test, y_test, C_values):
        """_summary_

        Args:
            X_train (_type_): _description_
            y_train (_type_): _description_
            X_test (_type_): _description_
            y_test (_type_): _description_
            C_values (_type_): _description_

        Returns:
            _type_: _description_
        """
        val_scores = []
        for c in C_values:
            lr = LogisticRegression()
            lr.fit(X_train, y_train)
            
            y_pred = lr.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            val_scores.append(score)
        optimal_c = C_values[val_scores.index(np.max(val_scores))]
        return optimal_c, val_scores