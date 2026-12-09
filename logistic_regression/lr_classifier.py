import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

import matplotlib.pyplot as plt

RANDOM_STATE = 42

def train_lr(X_train: np.ndarray, 
            y_train: np.ndarray,
            C_values: np.ndarray,
            scaling: str):
    """
    Trains an LR fit using X_train and y_train, iterating
    through all hyperparameter values specified by C_values.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): training labels
        C_values (np.ndarray): array of C values
        scaling (str): either 'ss' for Standard Scaling or 'mm' for
        Min-max Scaling

    Returns:
        optimal_C (float): the C value from C_values that achieves
        the highest validation score accuracy
        val_scores (list): contains a list of validation scores from
        each C value from C_values
        training_results (dict): contains the final model and train_scores
    """
    
    val_scores = []
    train_scores = []
    
    if scaling == 'ss': SCALER = StandardScaler()
    else: SCALER = MinMaxScaler()
    
    for C in C_values:
        # instead of just calling LR, we need to call the pipeline
        lr = make_pipeline(SCALER, LogisticRegression(C=C, max_iter=1000))
        cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE) # must apply scaling separately for each fold
        
        scores = cross_validate(estimator=lr, 
                                X=X_train, 
                                y=y_train, 
                                scoring='accuracy', 
                                cv=cv,
                                return_train_score=True)
        val_scores.append(scores['test_score'].mean())
        train_scores.append(scores['train_score'].mean())
        
    optimal_C = C_values[val_scores.index(np.max(val_scores))]
    
    final_model = make_pipeline(SCALER, LogisticRegression(C=optimal_C, max_iter=1000)) # again, apply scaling
    final_model.fit(X=X_train, y=y_train)
    
    # store training results
    training_results = {
        'final_model': final_model,
        'train_scores': train_scores,
    }
    
    return optimal_C, val_scores, training_results

def train_lr_rbf(X_train: np.ndarray, y_train: np.ndarray, C_values: np.ndarray, gamma_values: np.ndarray):
    """
    Train an LR model with RBF feature mapping, using RBFSampler. Iterate through all combinations
    of hyperparameters from C_values and gamma_values using GridSearchCV. Return the grid containing
    results of training/validation and the final model.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): training labels
        C_values (np.ndarray): array of C values
        gamma_values (np.ndarray): array of gamma values

    Returns:
        clf (GridSearchCV object): an object containing training/validation 
        results, best parameters, best scores, and fit times.
    """
    parameters = {'rbfsampler__gamma': gamma_values, 'logisticregression__C': C_values}
    
    model_rbf = make_pipeline(StandardScaler(), RBFSampler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    
    clf = GridSearchCV(model_rbf, parameters, scoring='accuracy', n_jobs=-1, cv=cv, return_train_score=True)
    
    # now fit model and send it back to predict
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