import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate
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
    
    final_model = LogisticRegression(C=optimal_C)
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

if __name__ == "__main__":
    print("---------------------------")
    print("LR Classification Model")
    print("---------------------------")
    
    # Fetch dataset (from features.npz)
    load_feats = np.load('data/features.npz')
    X_train = load_feats["training"]
    y_train = load_feats["training_labels"]
    X_test = load_feats["testing"]
    y_test = load_feats["testing_labels"]
    print("Dataset loading completed!")
    
    # Initialize model and scale (sorry I kinda put everything in one class lol)
    C_values = np.logspace(-3, 3, 20)
    X_train_ss, X_test_ss = standard_scaler(X_train=X_train, X_test=X_test)
    X_train_mm, X_test_mm = min_max_scaler(X_train=X_train, X_test=X_test)
    print("Dataset scaling completed!")
    
    optimal_C_ss, val_scores_ss, training_results_ss = train_lr(X_train=X_train_ss, y_train=y_train, C_values=C_values)
    optimal_C_mm, val_scores_mm, training_results_mm = train_lr(X_train=X_train_mm, y_train=y_train, C_values=C_values)
    print("LR training completed!")
    
    visualize_train_test_errors(training_results_ss['train_scores'], val_scores_ss, C_values)
    visualize_train_test_errors(training_results_mm['train_scores'], val_scores_mm, C_values)