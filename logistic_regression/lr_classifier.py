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

# def polynomial_pipeline(X_train: np.ndarray, y_train, C_values: np.ndarray):
#     X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train)
#     degrees = [2]
#     # degrees = [2, 3, 4, 5] # simply because more seems too much?; 1 is just normal linear regression
#     dimensions = [512]
#     # dimensions = [2**x for x in range(3, 10)]
#     best_deg = 0
#     best_C = 0
#     optimal_dims = []
#     val_scores = []
#     train_scores = []
#     for deg in degrees:
#         print(f"Debug: Currently only polynomial of degree {deg}")
#         # apply PCA
#         val_scores_tmp = []
#         train_scores_tmp = []
#         for d in dimensions:
#             val_tmp = [] # for C
#             train_tmp = []
#             for C in C_values:
#                 print(f"Debug: Currently only PCA of dimension {d}")
#                 model_poly = make_pipeline(PolynomialFeatures(deg), StandardScaler(), PCA(d), LogisticRegression(C=C, max_iter=1000))
#                 model_poly.fit(X_train, y_train)
                
#                 val_pred = model_poly.predict(X_val)
#                 val_score = accuracy_score(y_val, val_pred)
                
#                 train_pred = model_poly.predict(X_train)
#                 train_score = accuracy_score(y_train, train_pred)
                
#                 # scores = cross_validate(estimator=model_poly, 
#                 #                                 X=X_train, 
#                 #                                 y=y_train, 
#                 #                                 scoring='accuracy', 
#                 #                                 cv=5, # 5 for now, i'm ngl idk what to choose
#                 #                                 return_train_score=True)
#                 # val_scores_tmp.append(scores['test_score'].mean())
#                 # train_scores_tmp.append(scores['train_score'].mean())
#                 val_tmp.append(val_score)
#                 train_tmp.append(train_score)
#             best_C = C_values[val_tmp.index(np.max(val_tmp))]
#             val_scores_tmp.append(np.max(val_tmp))
#             train_scores_tmp.append(train_tmp[val_tmp.index(np.max(val_tmp))])
#         optimal_dim = dimensions[val_scores_tmp.index(np.max(val_scores_tmp))]
#         optimal_dims.append(optimal_dim)
#         print(f"Optimal dimensions for polynomial of degree {deg} is {optimal_dim}")
        
#         val_scores.append(np.max(val_scores_tmp))
#         train_scores.append(train_scores_tmp[val_scores_tmp.index(np.max(val_scores_tmp))])
#     best_deg = degrees[val_scores.index(np.max(val_scores))]
#     best_dim = optimal_dims[val_scores.index(np.max(val_scores))]
#     print(f"Best polynomial degree is {best_deg}. Best dimensions is {best_dim}. Best C value is {best_C}")
    
#     # generate final pipeline
#     model_poly = make_pipeline(PolynomialFeatures(best_deg), StandardScaler(), PCA(best_dim), LogisticRegression())
#     model_poly.fit_transform(X_train, y_train)
#     training_results = {
#         'final_model': model_poly,
#         'train_scores': train_scores,
#     }
#     return best_deg, best_dim, val_scores, training_results

# def polynomial_pipeline(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray):
#     # pca = PCA(X_train.shape[1])
#     # X_train_pca = pca.fit_transform(X_train)
#     # X_val_pca = pca.transform(X_val_std)
#     model_poly = make_pipeline(StandardScaler(), PCA(X_train.shape[1]), PolynomialFeatures(degree=1), LogisticRegression(max_iter=1000))
#     model_poly.fit(X_train, y_train)
    
#     # now we predict
#     res = model_poly.predict(X_test)
#     return res

# def rbf_pipeline(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray): 
#     model_poly = make_pipeline(StandardScaler(), RBFSampler(gamma=0.00000000001, random_state=10), LogisticRegression(max_iter=1000))
#     model_poly.fit(X_train, y_train)
    
#     # now we predict
#     res = model_poly.predict(X_test)
#     return res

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