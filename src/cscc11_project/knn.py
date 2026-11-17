import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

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
    k_values, train_scores, val_scores, best_model = train_KNN(X_train, y_train, X_val, y_val)
    visualize_train_test(k_values, train_scores, val_scores, "unmodified CNN")