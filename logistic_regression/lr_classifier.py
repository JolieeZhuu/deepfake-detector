import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

import matplotlib.pyplot as plt
import pandas as pd

def standard_scaler(X_train: np.ndarray, 
                    X_test: np.ndarray):
    """
    Standard scales the training set, and normalizes the testing set
    with respect to the training set's mean and standard deviation.

    Args:
        X_train (np.ndarray): training set
        X_test (np.ndarray): testing set

    Returns:
        (X_train_scaled, X_test_scaled): a tuple containing the results
        of normalizing the training and testing feature sets.
    """
    
    X_train_mean = np.mean(X_train, axis=0) # average across columns
    X_train_std = np.std(X_train, axis=0)
    X_train_scaled = (X_train - X_train_mean) / (X_train_std + 1e-6)
    
    # X_test should use training mean and std
    X_test_scaled = (X_test - X_train_mean) / (X_train_std + 1e-6)
    
    return (X_train_scaled, X_test_scaled)

def min_max_scaler(X_train: np.ndarray, 
                   X_test: np.ndarray):
    """
    Min-max scales the training set, and min-max scales the testing set
    with respect to the training set's min and max.

    Args:
        X_train (np.ndarray): training set
        X_test (np.ndarray): testing set

    Returns:
        (X_train_scaled, X_test_scaled): a tuple containing the results
        of scaling the training and testing feature sets.
    """
    
    X_train_min = np.min(X_train, axis=0)
    X_train_max = np.max(X_train, axis=0)
    X_train_scaled = (X_train - X_train_min) / (X_train_max - X_train_min + 1e-6)
    
    X_test_scaled = (X_test - X_train_min) / (X_train_max - X_train_min + 1e-6)
    
    return (X_train_scaled, X_test_scaled)

def train_lr(X_train: np.ndarray, 
            y_train: np.ndarray,
            C_values: np.ndarray):
    """
    Trains an LR fit using X_train and y_train, iterating
    through all hyperparameter values specified by C_values.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): testing set
        C_values (np.ndarray): array of C values

    Returns:
        optimal_C (float): the C value from C_values that achieves
        the highest validation score accuracy
        val_scores (list): contains a list of validation scores from
        each C value from C_values
        training_results (dict): contains the final model and train_scores
    """
    
    val_scores = []
    train_scores = []
    for C in C_values:
        lr = LogisticRegression(C=C, max_iter=1000) # default with reg=l2
        
        scores = cross_validate(estimator=lr, 
                                X=X_train, 
                                y=y_train, 
                                scoring='accuracy', 
                                cv=5,
                                return_train_score=True)
        val_scores.append(scores['test_score'].mean())
        train_scores.append(scores['train_score'].mean())
        
    optimal_C = C_values[val_scores.index(np.max(val_scores))]
    
    final_model = LogisticRegression(C=optimal_C, max_iter=1000)
    final_model.fit(X=X_train, y=y_train)
    
    # store training results
    training_results = {
        'final_model': final_model,
        'train_scores': train_scores,
    }
    
    return optimal_C, val_scores, training_results

def rbf_pipeline(X_train: np.ndarray, y_train: np.ndarray, C_values: np.ndarray, gamma_values: np.ndarray):
    parameters = {'rbfsampler__gamma': gamma_values, 'logisticregression__C': C_values}
    
    model_rbf = make_pipeline(StandardScaler(), RBFSampler(random_state=42), LogisticRegression(max_iter=1000))
    
    clf = GridSearchCV(model_rbf, parameters, scoring='accuracy', n_jobs=-1, cv=5, return_train_score=True)
    
    # now we predict
    clf.fit(X_train, y_train)
    return clf

def visualize_train_test_errors(train_scores: np.ndarray, 
                                test_scores: np.ndarray, 
                                C_values: np.ndarray,
                                title: str,
                                best_C: float):
    """
    Plots a training and testing line graph using train_scores and test_scores
    against C_values, with best_C labelled.

    Args:
        train_scores (np.ndarray): training scores for a particular model
        test_scores (np.ndarray): testing scores for a particular model
        C_values (np.ndarray): an array of C values that were train/validated on
        title (str): title of the plot for a particular model
        best_C (float): best C value chosen from C_values
    """
    plt.figure(figsize=(10, 6))
    plt.axvline(x=best_C, color='red', linestyle=':', linewidth=2, label=f'Optimal C={best_C}')
    plt.plot(C_values, train_scores, label='Training Accuracy', color='red', linestyle='-')
    plt.plot(C_values, test_scores, label='Validation Accuracy', color='blue', linestyle='--')

    plt.xlabel('Inverted Regularization Strength (C)')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.xscale('log')
    plt.legend()

    plt.show()

def analyze_model_performance(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Returns the accuracy score given y_true and y_pred.

    Args:
        y_true (np.ndarray): true labels for testing set
        y_pred (np.ndarray): predicted labels from fitted model
    """
    accuracy = accuracy_score(y_true, y_pred, normalize=True)
    
    print(f"Accuracy: {accuracy:.4f}")