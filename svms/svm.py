import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate, PredefinedSplit
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd

# TODO: test linear, RBF, and Polynomial kernel mapping!!!
RANDOM_STATE = 42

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

def train_svm_linear(X_train: np.ndarray, 
                     y_train: np.ndarray, 
                     X_val: np.ndarray, 
                     y_val: np.ndarray, 
                     C_values: np.ndarray):
    """
    Trains an SVM using the linear kernel and fits using X_train
    and y_train, iterating through all hyperparameter values specified 
    by C_values to determine the optimal C. Uses a fixed validation
    set defined by X_val and y_val for hyperparameter tuning.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): training set's labels
        X_val (np.ndarray): validation set
        y_val (np.ndarray): validation set's labels
        C_values (np.ndarray): an array of C values for 
        hyperparameter tuning

    Returns:
        clf (GridSearchSV object): an object containing training/validation 
        results, best parameters, best scores, and fit times.
    """
    # hyperparameters:
    # - C (reg. constant)
    train_fold = np.full(X_train.shape[0], -1)
    val_fold = np.full(X_val.shape[0], 0)
    test_fold = np.concatenate((train_fold, val_fold))
    pds = PredefinedSplit(test_fold)
    parameters = [
        {'C': C_values}
    ]
    svm_model = LinearSVC()
    clf = GridSearchCV(svm_model, parameters, scoring='accuracy', n_jobs=-1, cv=pds, return_train_score=True) # default is 5-fold?
    
    X = np.vstack((X_train, X_val))
    y = np.hstack((y_train, y_val))
    clf.fit(X, y)
    
    return clf

def train_svm_rbf(X_train: np.ndarray, 
                    y_train: np.ndarray, 
                    X_val: np.ndarray, 
                    y_val: np.ndarray, 
                    C_values: np.ndarray, 
                    gamma_values: np.ndarray):
    """
    Trains an SVM using the RBF kernel and fits using X_train
    and y_train, iterating through all hyperparameter values specified 
    by C_values and gamma_values to determine the optimal C and gamma. 
    Uses a fixed validation set defined by X_val and y_val for 
    hyperparameter tuning.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): training set's labels
        X_val (np.ndarray): validation set
        y_val (np.ndarray): validation set's labels
        C_values (np.ndarray): array of C values
        gamma_values (np.ndarray): array of gamma coefficient values

    Returns:
        clf (GridSearchCV object): an object containing training/validation 
        results, best parameters, best scores, and fit times.
    """
    # hyperparameters:
    # - C
    # - kernel
    # - gamma (for rbf)
    
    # we need to define test and val folds
    # train=-1, test=0
    train_fold = np.full(X_train.shape[0], -1)
    val_fold = np.full(X_val.shape[0], 0)
    test_fold = np.concatenate((train_fold, val_fold))
    pds = PredefinedSplit(test_fold)
    parameters = [
        {
            'C': C_values,
            'kernel': ['rbf'],
            'gamma': gamma_values
        }
    ]
    svm_model = SVC()
    clf = GridSearchCV(svm_model, parameters, scoring='accuracy', n_jobs=-1, cv=pds, return_train_score=True)
    
    # we need to combine our train+val
    X = np.vstack((X_train, X_val))
    y = np.hstack((y_train, y_val))
    clf.fit(X, y)
    return clf

def train_svm_poly(X_train: np.ndarray, 
                    y_train: np.ndarray, 
                    X_val: np.ndarray, 
                    y_val: np.ndarray, 
                    C_values: np.ndarray, 
                    degrees: list, 
                    gamma_values: np.ndarray, 
                    coef0_values: np.ndarray):
    """
    Trains an SVM using the polynomial kernel and fits using X_train
    and y_train, iterating through all hyperparameter values specified 
    by C_values, gamma_values, degrees, and coef0_values to determine 
    the optimal combination of hyperparameters. Uses a fixed validation 
    set defined by X_val and y_val for hyperparameter tuning.

    Args:
        X_train (np.ndarray): training set
        y_train (np.ndarray): training set's labels
        X_val (np.ndarray): validation set
        y_val (np.ndarray): validation set's labels
        C_values (np.ndarray): array of C values
        degrees (list): array of polynomial degrees
        gamma_values (np.ndarray): array of gamma coefficient values
        coef0_values (np.ndarray): array of coef0 values

    Returns:
        clf (GridSearchCV object): an object containing training/validation 
        results, best parameters, best scores, and fit times.
    """
    train_fold = np.full(X_train.shape[0], -1)
    val_fold = np.full(X_val.shape[0], 0)
    test_fold = np.concatenate((train_fold, val_fold))
    pds = PredefinedSplit(test_fold)
    parameters = [
        {
            'C': C_values,
            'kernel': ['poly'],
            'gamma': gamma_values,
            'degree': degrees,
            'coef0': coef0_values
        }
    ]
    svm_model = SVC()
    clf = GridSearchCV(svm_model, parameters, scoring='accuracy', n_jobs=-1, cv=pds, return_train_score=True)
    
    # we need to combine our train+val
    X = np.vstack((X_train, X_val))
    y = np.hstack((y_train, y_val))
    clf.fit(X, y)
    return clf

def return_train_test_scores(df: pd.DataFrame, parameter: str):
    """
    Returns the training and testing scores grouped by parameter.

    Args:
        df (pd.DataFrame): a table containing training and testing scores
        for all combinations of various parameters.
        parameter (str): either 'C' or 'gamma'

    Returns:
        train_scores: the train scores associated with the max test scores 
        test_scores: the max test scores for each value of parameter
    """

    # test scores
    series1 = df.groupby([parameter])['mean_test_score'].max() # find the row values associated with these
    test_scores = series1.to_numpy()
    
    # train scores
    filtered_df = df[df['mean_test_score'].isin(test_scores)] # there may be values that are the same!
    
    # technically, you should find the exact train scores associated to the C and gamma row
    series2 = filtered_df.groupby([parameter])['mean_train_score'].max() 
    train_scores = series2.to_numpy()
    return train_scores, test_scores

def visualize_train_test_errors(train_scores: np.ndarray, 
                                test_scores: np.ndarray, 
                                parameter_values: np.ndarray, 
                                x_label: str, 
                                title: str, 
                                best_param: float):
    """
    Plots a training and testing line graph using train_scores and test_scores
    against parameter_values, with best_param labelled.

    Args:
        train_scores (np.ndarray): training scores for a particular model
        test_scores (np.ndarray): testing scores for a particular model.
        parameter_values (np.ndarray): an array of hyperparameter values
        x_label (str): a label for x-axis related to parameter_values
        title (str): title of the plot for a particular model
        best_param (float): best_param, chosen from parameter_values
    """
    plt.figure(figsize=(10, 6))
    plt.axvline(x=best_param, color='red', linestyle=':', linewidth=2, label=f'Optimal Parameter={best_param}')
    plt.plot(parameter_values, train_scores, label='Training Accuracy', color='red', linestyle='-')
    plt.plot(parameter_values, test_scores, label='Validation Accuracy', color='blue', linestyle='--')

    plt.xlabel(x_label)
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