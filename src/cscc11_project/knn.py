import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import time

TEST_KNN_UNMODIFIED = False
TEST_KNN_SCALED = False
TEST_KNN_PCA = True

# from A3
def standard_scaler(
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return features standardized to zero mean and unit variance.

    Precondition
    ------------
        X_train is 2D with at least one row, and if X_test is
        given, X_test.shape[1] == X_train.shape[1]

    Parameters
    ----------
    X_train
        Shape (n_samples, n_features)
        Training feature matrix. Mean and std are computed from this.
    X_test
        Shape (m_samples, n_features)
        Test feature matrix. Transformed using training statistics.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        X_train scaled, shape (n_samples, n_features), if X_test is None.
        Otherwise (X_train_scaled, X_test_scaled), where X_test_scaled
        has shape (m_samples, n_features).

    Returns
    -------
    X_train_scaled or (X_train_scaled, X_test_scaled)
        X_train_scaled
            Shape (n_samples, n_features)
            Standardized training features with zero mean and unit variance.
        X_test_scaled
            Shape (m_samples, n_features), optional
            Standardized test features using training mean and std.

    Notes
    -----
    Fitting on training data only prevents data leakage — the test set
    statistics must never influence the transformation applied to either set.
    """
    # X_train.shape: (N, D)
    mean = np.mean(X_train, axis=0).reshape((1,-1)) # shape: (1, D)
    stdev = np.std(X_train, axis=0).reshape((1,-1)) # shape: (1, D)

    X_train_scaled = (X_train - mean) / (stdev + 1e-6)

    if (X_test is None):
        return X_train_scaled

    X_test_scaled = (X_test - mean) / (stdev + 1e-6)
    return (X_train_scaled, X_test_scaled)

def min_max_scaler(
        X_train: np.ndarray,
        X_test: np.ndarray | None=None
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return features scaled to [0, 1] range using
       the minimum and maximum values computed from the training set only.

    Precondition
    ------------
        X_train is 2D with at least one row, and if X_test is
        given, X_test.shape[1] == X_train.shape[1]

    Parameters
    ----------
    X_train
        Shape (n_samples, n_features)
        Training feature matrix. Min and max are computed from this.
    X_test
        Shape (m_samples, n_features)
        Test feature matrix. Transformed using training statistics.

    Returns
    -------
    X_train_scaled or (X_train_scaled, X_test_scaled)
        X_train_scaled
            Shape (n_samples, n_features)
            Scaled training features with values in [0, 1].
    X_test_scaled
        Shape (m_samples, n_features), optional
        Scaled test features using training min and max. Values may fall
        outside [0, 1] if test data contains values outside the training range.

    Notes
    -----
    Min and max are computed from training data only to prevent data leakage.
    Unlike StandardScaler, MinMaxScaler is sensitive to outliers since a single
    extreme value shifts the min or max and compresses all other values.
    """
    # X_train.shape: (N, D)
    mini = np.min(X_train, axis=0).reshape((1,-1)) # shape: (1, D)
    maxi = np.max(X_train, axis=0).reshape((1,-1)) # shape: (1, D)

    X_train_scaled = (X_train - mini) / (maxi - mini + 1e-6)

    if (X_test is None):
        return X_train_scaled

    X_test_scaled = (X_test - mini) / (maxi - mini + 1e-6)
    return (X_train_scaled, X_test_scaled)

# from A3
def get_k_values(n: int):
    sqrt_n = int(np.sqrt(n))
    k_values = np.concatenate([
        np.arange(1, sqrt_n, 2),
        np.logspace(np.log10(sqrt_n), np.log10(n//2), 20)
    ]).astype(int)
    k_values = np.unique(k_values)
    return k_values

def train_KNN(X_train, y_train, X_test, y_test):
    n = len(y_train)
    k_values = get_k_values(n)
    train_scores, test_scores = [], []

    for k in k_values:
        model = KNeighborsClassifier(int(k))

        model.fit(X_train, y_train)
        train_scores.append(model.score(X_train, y_train))
        test_scores.append(model.score(X_test, y_test))

    best_k = k_values[np.argmax(test_scores)]
    best_model = KNeighborsClassifier(best_k)
    return k_values, train_scores, test_scores, best_model

def visualize_train_test(values, train_scores, test_scores, feature_name, model_name="KNN"):
    _, ax = plt.subplots()
    ax.plot(values, test_scores, color = 'g', label = 'validation accuracy')
    ax.plot(values, train_scores, color = 'b', label = 'training accuracy')
    plt.ylabel('accuracy')
    if model_name == "KNN":
        plt.xscale('symlog', linthresh=33, linscale=1)
        plt.xlabel('K')
        plt.title(f'Effect of K on accuracy for KNN {feature_name}')
        plt.axvline(x=values[np.argmax(test_scores)], color='red', linestyle=':', linewidth=2, label='optimal K')
    elif model_name == "RF":
        plt.xlabel('min_samples_leaf')
        plt.title(f'Effect of min leaf size on accuracy for RF {feature_name}')
        plt.axvline(x=values[np.argmax(test_scores)], color='red', linestyle=':', linewidth=2, label='optimal min leaf size')
    elif model_name == "LR":
        plt.xscale('log')
        plt.xlabel('C (inverse regularization coeff)')
        plt.title(f'Effect of reducing regularization on accuracy for LR {feature_name}')
        plt.axvline(x=values[np.argmax(test_scores)], color='red', linestyle=':', linewidth=2, label='optimal C')
    ax.legend()

    plt.show()

# for testing
if __name__ == "__main__":
    with np.load("data/features.npz") as data:
        training = data["training"]
        training_labels = data["training_labels"]
        testing = data["testing"]
        testing_labels = data["testing_labels"]
    print(training.shape)
    print(training_labels.shape)
    print(testing.shape)
    print(testing_labels.shape)
    X_train, X_val, y_train, y_val = train_test_split(training, training_labels, test_size=0.2)

    if TEST_KNN_UNMODIFIED:
        start = time.perf_counter()
        k_values, train_scores, val_scores, _ = train_KNN(X_train, y_train, X_val, y_val)
        end = time.perf_counter()
        print("Unmodified KNN")
        print(f"Training took {end - start:.4f} seconds")
        visualize_train_test(k_values, train_scores, val_scores, "unmodified CNN")
        print(f"Best K: {k_values[np.argmax(val_scores)]} \t Accuracy: {max(val_scores)}")
    if TEST_KNN_SCALED:
        start = time.perf_counter()
        X_train_std, X_val_std = standard_scaler(X_train, X_val)
        k_values_std, train_scores_std, val_scores_std, _ = train_KNN(X_train_std, y_train, X_val_std, y_val)
        end = time.perf_counter()
        print("Standard Scaled KNN")
        print(f"Training took {end - start:.4f} seconds")
        print(f"Best K: {k_values_std[np.argmax(val_scores_std)]} \t Accuracy: {max(val_scores_std)}")

        start = time.perf_counter()
        X_train_mm, X_val_mm = standard_scaler(X_train, X_val)
        k_values_mm, train_scores_mm, val_scores_mm, _ = train_KNN(X_train_mm, y_train, X_val_mm, y_val)
        end = time.perf_counter()
        print("MinMax Scaled KNN")
        print(f"Training took {end - start:.4f} seconds")
        print(f"Best K: {k_values_mm[np.argmax(val_scores_mm)]} \t Accuracy: {max(val_scores_mm)}")
    if TEST_KNN_PCA:
        # TODO: maybe graph this?
        X_train_std, X_val_std = standard_scaler(X_train, X_val)
        dimensions = 512
        best_dim = 512
        best_acc = 0
        dim_vals = []
        acc_vals = []

        while dimensions >= 8:
            print(f"Testing KNN with PCA reducing dimensions to {dimensions}")

            start = time.perf_counter()
            pca = PCA(dimensions)
            X_train_pca = pca.fit_transform(X_train_std)
            X_val_pca = pca.transform(X_val_std)
            k_values_pca, train_scores_pca, val_scores_pca, _ = train_KNN(X_train_pca, y_train, X_val_pca, y_val)
            end = time.perf_counter()

            print(f"Training took {end - start:.4f} seconds")
            print(f"Best K: {k_values_pca[np.argmax(val_scores_pca)]} \t Accuracy: {max(val_scores_pca)}")
            dim_vals.append(dimensions)
            acc_vals.append(max(val_scores_pca))

            if max(val_scores_pca) > best_acc:
                best_acc = max(val_scores_pca)
                best_dim = dimensions

            dimensions //= 2

        print(f"best accuracy of {best_acc:.4f} was attained with {best_dim} dimensions.")
        plt.plot(dim_vals, acc_vals)
        plt.xscale("log")
        plt.xlabel("number of dimensions")
        plt.ylabel("accuracy")
        plt.title(f'Effect of reducing dimensions on accuracy for KNN')
        plt.axvline(x=best_dim, color='red', linestyle=':', linewidth=2, label='optimal dim')
        plt.legend()
        plt.show()
