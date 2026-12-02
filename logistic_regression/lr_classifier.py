import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

import matplotlib.pyplot as plt

def standard_scaler(X_train: np.ndarray, 
                    X_test: np.ndarray | None = None):
    
    X_train_mean = np.mean(X_train, axis=0) # average across columns
    X_train_std = np.std(X_train, axis=0)
    X_train_scaled = (X_train - X_train_mean) / (X_train_std + 1e-6)
    
    # if X_test == None:
    #     return X_train_scaled
    
    # X_test should use training mean and std
    X_test_scaled = (X_test - X_train_mean) / (X_train_std + 1e-6)
    
    return (X_train_scaled, X_test_scaled)

def min_max_scaler(X_train: np.ndarray, X_test: np.ndarray | None = None):
    
    X_train_min = np.min(X_train, axis=0)
    X_train_max = np.max(X_train, axis=0)
    X_train_scaled = (X_train - X_train_min) / (X_train_max - X_train_min + 1e-6)
    
    # if X_test == None:
    #     return X_train_scaled
    
    X_test_scaled = (X_test - X_train_min) / (X_train_max - X_train_min + 1e-6)
    
    return (X_train_scaled, X_test_scaled)

def train_lr(X_train: np.ndarray, 
            y_train: np.ndarray,
            C_values: np.ndarray):
    
    val_scores = []
    train_scores = []
    for C in C_values:
        lr = LogisticRegression(C=C, max_iter=1000) # default with reg=l2...what about elasticnet? and max_iter...
        
        # i'm pretty sure cross_validate includes fitting
        scores = cross_validate(estimator=lr, 
                                X=X_train, 
                                y=y_train, 
                                scoring='accuracy', 
                                cv=5, # 5 for now, i'm ngl idk what to choose
                                return_train_score=True)
        val_scores.append(scores['test_score'].mean())
        train_scores.append(scores['train_score'].mean())
        
    optimal_C = C_values[val_scores.index(np.max(val_scores))]
    
    final_model = LogisticRegression(C=optimal_C, max_iter=1000)
    final_model.fit(X=X_train, y=y_train)
    
    # Store training results
    training_results = {
        'final_model': final_model,
        'train_scores': train_scores,
    }
    
    return optimal_C, val_scores, training_results

def visualize_train_test_errors(train_scores, test_scores, C_values):
    plt.figure(figsize=(10, 6))
    plt.plot(C_values, train_scores, label='Training Accuracy', color='red', linestyle='-')
    plt.plot(C_values, test_scores, label='Validation Accuracy', color='blue', linestyle='--')

    plt.xlabel('Inverted Regularization Strength (C)')
    plt.ylabel('Accuracy')
    plt.title(f"C vs. Accuracy")
    plt.xscale('log')
    plt.legend()

    plt.show()

def analyze_model_performance(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred, normalize=True)
    
    print(f"Accuracy: {accuracy:.4f}")
    
    # return {"accuracy": accuracy}