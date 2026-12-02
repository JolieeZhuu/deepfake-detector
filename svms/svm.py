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
                    X_test: np.ndarray | None = None):
    
    X_train_mean = np.mean(X_train, axis=0) # average across columns
    X_train_std = np.std(X_train, axis=0)
    X_train_scaled = (X_train - X_train_mean) / (X_train_std + 1e-6)
    
    # X_test should use training mean and std
    X_test_scaled = (X_test - X_train_mean) / (X_train_std + 1e-6)
    
    return (X_train_scaled, X_test_scaled)


# TO DO FOR LOGISTIC REGRESSION: YOU FORGOT MAX_ITER=1000 IN THE TESTING MODEL

def train_svm_linear(X_train, y_train, X_val, y_val, C_values):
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

def train_svm_rbf(X_train, y_train, X_val, y_val, C_values, gamma_values):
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

def train_svm_poly(X_train, y_train, X_val, y_val, C_values, degrees, gamma_values, coef0_values):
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

def return_train_test_scores(df, parameter: str):
    # test scores
    series1 = df.groupby([parameter])['mean_test_score'].max() # find the row values associated with these
    test_scores = series1.to_numpy()
    
    # train scores
    filtered_df = df[df['mean_test_score'].isin(test_scores)] # there may be values that are the same!
    # print(filtered_df)
    
    # technically, you should find the exact train scores associated to the C and gamma row
    series2 = filtered_df.groupby([parameter])['mean_train_score'].max() 
    train_scores = series2.to_numpy()
    return train_scores, test_scores

def visualize_train_test_errors(train_scores, test_scores, parameter_values, x_label, title):
    plt.figure(figsize=(10, 6))
    plt.plot(parameter_values, train_scores, label='Training Accuracy', color='red', linestyle='-')
    plt.plot(parameter_values, test_scores, label='Validation Accuracy', color='blue', linestyle='--')

    plt.xlabel(x_label)
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.xscale('log')
    plt.legend()

    plt.show()

def analyze_model_performance(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred, normalize=True)
    
    print(f"Accuracy: {accuracy:.4f}")