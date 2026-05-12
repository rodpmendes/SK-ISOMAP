#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Supervised K-ISOMAP for dimensionality reduction based metric learning

Python code to reproduce the results of the paper

Additional comparisons
    LFDA
    LMNN
    NCA
    Local Discriminant Embedding
    Marginal Fisher Analysis
    supervised LPP

"""

# Imports
import warnings
import numpy as np
import scipy as sp
import networkx as nx
import matplotlib.pyplot as plt
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from numpy import sqrt
from numpy.linalg import norm
from sklearn import preprocessing
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
import time
import pandas as pd
import os
import datetime

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

import numpy as np

def estimate_k_parametric(dados, max_k=50):
    """Estimate k for k-NN via a simple parametric distance-ratio method.

    This function implements a minimal-API version of the Levina–Bickel-style
    idea: for each k, compute the neighbor-distance ratios r_k = d_{k+1} / d_k,
    fit a Gamma distribution to r_k (with loc fixed at 0), score by AIC, and
    return the k that minimizes AIC. Ratios make the procedure scale-invariant
    without exposing extra parameters.

    Args:
        dados (array-like of shape (n_samples, n_features)):
            Input data matrix.
        max_k (int, optional):
            Maximum neighborhood size to consider (we evaluate ratios up to
            max_k-1). It is internally capped at n-1. Defaults to 50.

    Returns:
        int: Estimated optimal k (in [1, n-1]).
    """
    # Local imports to keep the signature minimal and avoid global deps.
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import gamma

    X = np.asarray(dados)
    n = X.shape[0]
    if n < 3:
        # Degenerate case: not enough samples for a meaningful neighborhood search.
        return max(1, n - 1)

    # Standardize for numerical stability (ratios are scale-invariant, but
    # scaling helps the neighbor search and guards against extreme feature scales).
    X = StandardScaler().fit_transform(X)

    # Cap max_k to a valid range.
    max_k = int(min(max_k, n - 1))
    if max_k <= 1:
        return 1

    # Compute kNN distances (ask for max_k+1 to include the self-distance at col 0).
    nn = NearestNeighbors(n_neighbors=max_k + 1, algorithm="auto").fit(X)
    dists, _ = nn.kneighbors(X)
    dists = dists[:, 1:]  # drop self-distance (zeros)

    # Compute ratios r_k = d_{k+1} / d_k  -> shape (n, max_k-1)
    ratios = dists[:, 1:] / np.maximum(dists[:, :-1], 1e-12)
    k_grid = np.arange(1, max_k)  # we have ratios up to k = max_k-1

    # We'll use AIC = -2 * loglik + 2 * p, with p=2 for Gamma (shape, scale) and loc=0 fixed.
    aic = np.full_like(k_grid, np.inf, dtype=float)

    for i, k in enumerate(k_grid):
        r_k = ratios[:, k - 1]
        # Keep finite positive ratios
        r_k = r_k[np.isfinite(r_k) & (r_k > 0)]
        if r_k.size == 0:
            continue

        # Light robust trimming (fixed 1%–99%) to reduce tail influence, no extra params.
        lo, hi = np.quantile(r_k, 0.01), np.quantile(r_k, 0.99)
        r_k = r_k[(r_k >= lo) & (r_k <= hi)]
        if r_k.size == 0:
            continue

        try:
            # Fit Gamma with loc=0 (natural for positive ratios)
            shape, loc, scale_hat = gamma.fit(r_k, floc=0.0)
            ll = np.sum(gamma.logpdf(r_k, a=shape, loc=loc, scale=scale_hat))
            aic[i] = -2.0 * ll + 2.0 * 2  # p=2 (shape, scale)
        except Exception:
            # Leave AIC as +inf if fitting fails for this k
            pass

    # Choose k with minimum AIC; map index back (index 0 -> k=1).
    best_idx = int(np.argmin(aic))
    k_opt = int(k_grid[best_idx]) if np.isfinite(aic[best_idx]) else 1

    # Keep k within [1, n-1]
    return max(2, min(k_opt, n - 1))

def estimate_k_parametric_old(dados, max_k=50):
    """
    Estimates optimal k using a parametric MLE approach.
    Args:
        dados: numpy array (n_samples x n_features)
        max_k: maximum number of neighbors to test
    Returns:
        k_mle: estimated k
    """
    from scipy.stats import expon
    n = dados.shape[0]
    max_k = min(max_k, n-1)  # garante que não ultrapasse número de amostras
    nbrs = sknn.NearestNeighbors(n_neighbors=max_k+1).fit(dados)  # +1 para incluir self
    distances, _ = nbrs.kneighbors(dados)
    distances = distances[:, 1:]  # ignora self-distance
    log_likelihoods = []
    for k in range(1, max_k+1):
        d_k = distances[:, k-1]
        loc, scale = expon.fit(d_k, floc=0)
        ll = np.sum(expon.logpdf(d_k, loc=loc, scale=scale))
        log_likelihoods.append(ll)
    k_mle = np.argmax(log_likelihoods) + 1
    return max(2, k_mle)

import numpy as np

def estimate_k_nonparam(dados, max_k=50):
    """Estimate k for k-NN using a non-parametric elbow (Kneedle-style) on k-th neighbor distances.

    This method makes no distributional (parametric) assumptions about neighbor distances.
    It exploits the typical shape of the mean k-th neighbor distance curve, which grows
    quickly for small k and then saturates as neighborhoods become too large. The "elbow"
    marks the transition between informative local neighborhoods and over-smoothed ones.

    Procedure:
      1) Standardize features to stabilize nearest-neighbor geometry.
      2) For k = 1..K, compute the mean distance to the k-th neighbor across all samples.
      3) Normalize both axes to [0, 1]. Apply the Kneedle heuristic for increasing curves:
         choose the k that maximizes g(k) = y(k) - x(k), where x is normalized k and y
         is the normalized mean distance. The elbow corresponds to the largest vertical
         gap above the diagonal y = x.
      4) Return at least 2 for practical k-NN usage.

    Args:
        dados (array-like of shape (n_samples, n_features)):
            Input data matrix.
        max_k (int, optional):
            Maximum neighborhood size to consider. Internally clipped to n-1.
            Defaults to 50.

    Returns:
        int: Estimated k (at least 2 and at most n-1).
    """
    # Local imports keep the public signature minimal.
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(dados)
    n = X.shape[0]

    # Edge cases: tiny datasets cannot support large neighborhoods.
    if n <= 3:
        return max(2, n - 1)

    # 1) Standardize to unit variance/zero mean for stable NN geometry.
    X = StandardScaler().fit_transform(X)

    # Cap K to a valid range and include self-distance by asking +1 neighbor.
    K = int(min(max_k, n - 1))
    if K < 2:
        return 2

    nn = NearestNeighbors(n_neighbors=K + 1, algorithm="auto").fit(X)
    dists, _ = nn.kneighbors(X)       # shape: (n, K+1), with self at column 0
    dists = dists[:, 1:]              # drop self; shape: (n, K)

    # 2) Mean distance to the k-th neighbor for k=1..K.
    mean_dk = np.mean(dists, axis=0)  # shape: (K,)

    # Enforce monotonicity (numerical guard): the k-th neighbor distance
    # should be non-decreasing in k. This reduces spurious local dips.
    mean_dk = np.maximum.accumulate(mean_dk)

    # Degenerate curve: if flat or invalid, fall back to a small, safe k.
    if (not np.all(np.isfinite(mean_dk))) or np.allclose(mean_dk, mean_dk[0]):
        return min(max(2, 3), K)

    # 3) Kneedle for increasing curves.
    # Normalize x in [0,1] (k index 1..K => x in [0,1]) and y in [0,1].
    if K == 1:
        return 2
    x = (np.arange(1, K + 1) - 1) / (K - 1)
    y = (mean_dk - mean_dk.min()) / (mean_dk.max() - mean_dk.min() + 1e-12)

    # g(k) = y - x; pick the k with maximum vertical deviation from the diagonal.
    g = y - x
    k_star = int(np.argmax(g) + 1)  # +1 because k starts at 1

    # 4) Practical bounds: at least 2, at most n-1.
    k_star = max(2, min(k_star, K))
    return k_star


# PCA implementation
def myPCA(dados, d):
    # Eigenvalues and eigenvectors of the covariance matrix
    v, w = np.linalg.eig(np.cov(dados.T))
    # Sort the eigenvalues
    ordem = v.argsort()
    # Select the d eigenvectors associated to the d largest eigenvalues
    maiores_autovetores = w[:, ordem[-d:]]
    # Projection matrix
    Wpca = maiores_autovetores
    # Linear projection into the 2D subspace
    novos_dados = np.dot(Wpca.T, dados.T)
    return novos_dados

# Supervised PCA implementation (variation from paper Supervised Principal Component Analysis - Pattern Recognition)
def SupervisedPCA(dados, labels, d):
    dados = dados.T
    m = dados.shape[0]      # number of samples
    n = dados.shape[1]      # number of features
    I = np.eye(n)
    U = np.ones((n, n))
    H = I - (1/n)*U
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                L[i, j] = 1
    Q1 = np.dot(dados, H)
    Q2 = np.dot(H, dados.T)
    Q = np.dot(np.dot(Q1, L), Q2)
    # Eigenvalues and eigenvectors of the covariance matrix
    v, w = np.linalg.eig(Q)
    # Sort the eigenvalues
    ordem = v.argsort()
    # Select the d eigenvectors associated to the d largest eigenvalues
    maiores_autovetores = w[:, ordem[-d:]]
    # Projection matrix
    Wpca = maiores_autovetores
    # Linear projection into the 2D subspace
    novos_dados = np.dot(Wpca.T, dados)
    return novos_dados

# SK-ISOMAP implementation
def SK_Isomap(dados, k, d, target, regular_isomap=False):
    n = dados.shape[0]
    m = dados.shape[1]
    # Matrix to store the tangent spaces
    matriz_pcs = np.zeros((n, m, m))
    # Generate KNN graph
    knnGraph = sknn.kneighbors_graph(dados, n_neighbors=k, mode='connectivity')
    A = knnGraph.toarray()
    # Computes the means and covariance matrices for each patch
    for i in range(n):       
        vizinhos = A[i, :]
        indices = vizinhos.nonzero()[0]
        if len(indices) == 0:   # Isolated points
            matriz_pcs[i, :, :] = np.eye(m)    # Autovetores nas colunas
        else:
            amostras = dados[indices]
            v, w = np.linalg.eig(np.cov(amostras.T))
            # Sort the eigenvalues
            ordem = v.argsort()
            # Select the d eigenvectors associated to the d largest eigenvalues
            maiores_autovetores = w[:, ordem[::-1]]     
            # Projection matrix
            Wpca = maiores_autovetores  # Autovetores nas colunas
            matriz_pcs[i, :, :] = Wpca
    # Defines the patch-based matrix (graph)
    B = A.copy()
    for i in range(n):
        for j in range(n):
            if B[i, j] > 0:
                if regular_isomap:
                    # Ablation: ignore class-specific curvature
                    B[i,j] = np.linalg.norm(dados[i]-dados[j])
                else:
                    delta = norm(matriz_pcs[i, :, :] - matriz_pcs[j, :, :], axis=0)
                    if delta.size == 0:  # Tratar delta vazio
                        delta = np.zeros(m)
                    if target[i] == target[j]:
                        B[i, j] = min(delta)
                    else:
                        B[i, j] = sum(delta)
    # Computes geodesic distances in B
    G = nx.from_numpy_array(B)
    D = nx.floyd_warshall_numpy(G)  
    
    # Substitui infs por maior valor finito - evitar NaNs em D quando k muito pequeno
    D[np.isinf(D)] = np.nanmax(D[~np.isinf(D)])
    
    
    # Computes centering matrix H
    H = np.eye(n, n) - (1/n)*np.ones((n, n))
    # Computes the inner products matrix B
    B = -0.5*H.dot(D**2).dot(H)
    # Remove infs e nans
    maximo = np.nanmax(B[B != np.inf])  
    B[np.isnan(B)] = 0
    B[np.isinf(B)] = maximo
    # Eigeendecomposition
    lambdas, alphas = sp.linalg.eigh(B)
    # Sort eigenvalues and eigenvectors
    indices = lambdas.argsort()[::-1]
    lambdas = lambdas[indices]
    alphas = alphas[:, indices]
    # Select the d largest eigenvectors
    lambdas = lambdas[0:d]
    alphas = alphas[:, 0:d]
    # Computes the intrinsic coordinates
    output = alphas*np.sqrt(lambdas)
    return output

# Train and test eight different supervised classifiers
def Classification(dados, target, method):
    lista = []
    # 50% for training and 40% for testing
    X_train, X_test, y_train, y_test = train_test_split(dados.real, target, test_size=0.5, random_state=42)
    # KNN
    neigh = KNeighborsClassifier(n_neighbors=5)
    neigh.fit(X_train, y_train) 
    pred = neigh.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # SMV
    svm = SVC(gamma='auto')
    svm.fit(X_train, y_train) 
    pred = svm.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    pred = nb.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Decision Tree
    dt = DecisionTreeClassifier(random_state=0)
    dt.fit(X_train, y_train)
    pred = dt.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Quadratic Discriminant 
    
    counts = pd.Series(y_train).value_counts()
    valid_classes = counts[counts > 1].index  # mantém classes com >1 amostra
    mask = np.isin(y_train, valid_classes)
    X_train_filtered = X_train[mask]
    y_train_filtered = y_train[mask]
    
    
    qda = QuadraticDiscriminantAnalysis()
    #qda.fit(X_train, y_train)
    qda.fit(X_train_filtered, y_train_filtered)
    pred = qda.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    
    
    # MPL classifier
    mpl = MLPClassifier(hidden_layer_sizes=(100,), activation='logistic', max_iter=1000)
    mpl.fit(X_train, y_train)
    pred = mpl.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Gaussian Process
    gpc = GaussianProcessClassifier()
    gpc.fit(X_train, y_train)
    pred = gpc.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Random Forest Classifier
    rfc = RandomForestClassifier()
    rfc.fit(X_train, y_train)
    pred = rfc.predict(X_test)
    acc = balanced_accuracy_score(pred, y_test)
    lista.append(acc)
    # Computes the Silhoutte coefficient
    sc = metrics.silhouette_score(dados, target, metric='euclidean')
    # Computes the average accuracy
    average = sum(lista)/len(lista)
    maximo = max(lista)
    print()
    print('Maximum balanced accuracy for %s features: %f' %(method, maximo))
    print()
    return [sc, average, maximo]

# Plot the scatterplots dor the 2D output data
def PlotaDados(dados, labels, metodo, img_title):
    nclass = len(np.unique(labels))
    if metodo == 'LDA':
        if nclass == 2:
            return -1
    # Encode the labels as integers
    lista = []
    for x in labels:
        if x not in lista:  
            lista.append(x)     
    # Map labels to numbers
    rotulos = []
    for x in labels:  
        for i in range(len(lista)):
            if x == lista[i]:  
                rotulos.append(i)
    rotulos = np.array(rotulos)
    if nclass > 11:
        cores = ['black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna', 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki', 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen', 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue', 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm', 'mediumvioletred', 'palevioletred', 'black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna', 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki', 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen', 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue', 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm', 'mediumvioletred', 'palevioletred', 'black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna', 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki', 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen', 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue', 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm', 'mediumvioletred', 'palevioletred', 'black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna', 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki', 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen', 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue', 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm', 'mediumvioletred', 'palevioletred']
        np.random.shuffle(cores)
    else:
        cores = ['blue', 'red', 'green', 'black', 'cyan', 'magenta', 'orange', 'darkkhaki', 'brown', 'purple', 'salmon']
    plt.figure(1)
    for i in range(nclass):
        indices = np.where(rotulos==i)[0]
        cor = cores[i]
        #plt.scatter(dados[indices, 0], dados[indices, 1], c=cor, alpha=0.4, marker='.')
        if dados.shape[1] >= 2:  # tem pelo menos 2 colunas
            plt.scatter(dados[indices, 0], dados[indices, 1], c=cor, alpha=0.4, marker='.')
        elif dados.shape[1] == 1:  # só 1 coluna
            plt.scatter(range(len(indices)), dados[indices, 0], c=cor, alpha=0.4, marker='.')
        else:
            raise ValueError("O array 'dados' não tem colunas suficientes para o scatter.")
    
    nome_arquivo = metodo + '.png'
    save_path = os.path.join(img_dir, f"{nome_arquivo}")
    
    plt.title(img_title +' clusters')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


datasets_article = [
    ("digits", 1),
    ("optdigits", 1),
    ("car-evaluation", 1),
    ("wine-quality-white", 1),
    ("wine-quality-red", 1),
    ("glass", 1),
    ("ecoli", 1),
    ("vowel", 2),
    ("collins", 4),
    ("energy-efficiency", 1),
    ("satimage", 1),
    ("led24", 1),
    ("tic-tac-toe", 1),
    ("balance-scale", 1),
    ("diabetes", 1),
    ("mfeat-karhunen", 1),
    ("mfeat-pixel", 1),
    ("grub-damage", 2),
    ("banknote-authentication", 1),
    ("vehicle", 1),
    ("ionosphere", 1),
    ("wall-robot-navigation", 1),
    ("CIFAR_10_small", 1),
    ("pendigits", 1),
    ("artificial-characters", 1),
    ("waveform-5000", 1),
    ("nursery", 1),
    ("eye_movements", 1),
    ("Indian_pines", 1),
    ("GesturePhaseSegmentationProcessed", 1),
    ("zoo", 1),
    ("thyroid-dis", 1),
    ("one-hundred-plants-shape", 1),
    ("one-hundred-plants-texture", 1),
    ("MNIST_784", 1),
    ("cnae-9", 1)
]

datasets_ordered = [
    ("zoo", 1),
    ("glass", 1),
    ("ecoli", 1),
    ("balance-scale", 1),
    ("energy-efficiency", 1),
    ("vehicle", 1),
    ("vowel", 1),
    ("collins", 1),
    ("cnae-9", 1),
    ("wine-quality-red", 1),
    ("one-hundred-plants-texture", 1),
    ("one-hundred-plants-shape", 1),
    ("car-evaluation", 1),
    ("digits", 1),
    ("mfeat-karhunen", 1),
    ("mfeat-pixel", 1),
    ("pendigits", 1),
    ("Indian_pines", 1),
    ("GesturePhaseSegmentationProcessed", 1),
    ("artificial-characters", 1),
    ("thyroid-dis", 1),
    ("led24", 1),
    ("nursery", 1),
    ("eye_movements", 1),
    ("MNIST_784", 1),
    ("CIFAR_10_small", 1),
    ("wine-quality-white", 1),
    ("waveform-5000", 1),
    ("wall-robot-navigation", 1),
    ("optdigits", 1),
    ("satimage", 1),
    ("tic-tac-toe", 1),
    ("diabetes", 1),
    ("grub-damage", 2),
    ("banknote-authentication", 1),
    ("ionosphere", 1)
]

datasets = datasets_ordered

all_results = []
num_runs = 1
regular_isomap=True

csv_file = f"k_variation_results_ablation{int(regular_isomap)}_all_datasets.csv"

base_dir = os.path.dirname(os.path.abspath(__file__))
files_dir = os.path.join(base_dir, "files")
os.makedirs(files_dir, exist_ok=True)
#csv_file = "./files/k_variation_results_v3.csv"
csv_file = os.path.join(files_dir, csv_file)

img_dir = os.path.join(base_dir, "img")
os.makedirs(img_dir, exist_ok=True)


k_variation_results = {}
    
for dataset_name, v in datasets:
    print(f"\nProcessing {dataset_name}...")
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if dataset_name == 'digits':
        X = skdata.load_digits()
    else:
        X = skdata.fetch_openml(name=dataset_name, version=v)
        
    dados = X['data']
    target = X['target']
                            
    n = dados.shape[0]
    m = dados.shape[1]
    c = len(np.unique(target))
    
    k_variation = [2, 3, 4, 5, 10, 20, 30, 40, 50, 100]
    k_p_prior = 0
    k_np_prior = 0
    
    for run in range(1, num_runs + 1):
        try:
            
            if 'details' in X.keys():    
                if X['details']['name'] == 'GesturePhaseSegmentationProcessed':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.25, random_state=42)
                if X['details']['name'] == 'Indian_pines':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.25, random_state=42)
                if X['details']['name'] == 'CIFAR_10_small':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.2, random_state=42)
                    dados = myPCA(dados, 30).real.T
                elif X['details']['name'] == 'pendigits':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.2, random_state=42)
                elif X['details']['name'] == 'artificial-characters':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.25, random_state=42)
                elif X['details']['name'] == 'nursery':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.25, random_state=42)            
                elif X['details']['name'] == 'eye_movements':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.3, random_state=42)
                elif X['details']['name'] == 'mnist_784':
                    dados, lixo, target, garbage = train_test_split(dados, target, train_size=0.05, random_state=42)
                    dados = myPCA(dados, 50).real.T
            
            # Treat categorical features
            if not isinstance(dados, np.ndarray):
                cat_cols = dados.select_dtypes(['category']).columns
                dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
                dados = dados.to_numpy()
            le = LabelEncoder()
            le.fit(target)
            target = le.transform(target)

            # Number of neighbors
            k_p = estimate_k_parametric(dados, max_k=100)
            k_np = estimate_k_nonparam(dados, max_k=100)
            nn = round(sqrt(n))     # Número de vizinhos = raiz quadrada de n
            if k_p != k_p_prior and k_p not in k_variation:
                k_variation.append(k_p)
            if k_np != k_np_prior and k_np not in k_variation:
                k_variation.append(k_np)
            if nn not in k_variation:
                k_variation.append(nn)    
            
            k_variation = sorted(k_variation)
            
            print()
            print('Number of samples (n): ', n)
            print('Number of features (m): ', m)
            print('Number of classes (c): ', c)
            print('Number of Neighbors in k-NN graph (k): ', nn)
            print('Parametric k:', k_p)
            print('Non-Parametric k:', k_np)
            print()
            # print('Press enter to continue...')
            # input()
            
            # Data standardization (to deal with variables having different units/scales)
            dados = preprocessing.scale(dados)
            
            for k in k_variation:
                print(f"\nK variation {k}...")
                
                k_variation_results = {}
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                k_variation_results["Timestamp"] = timestamp
                k_variation_results["dataset_name"] = dataset_name
                k_variation_results["run_time"] = run
                k_variation_results["n_samples"] = n
                k_variation_results["n_features"] = m
                k_variation_results["n_classes"] = c
                k_variation_results["nn"] = nn
                k_variation_results["k"] = k
                k_variation_results["k_p"] = k_p
                k_variation_results["k_np"] = k_np
                
                # SK-ISOMAP
                start = time.time()
                dados_skiso = SK_Isomap(dados, k, 2, target, regular_isomap)
                end = time.time()
                k_variation_results["SUP K-ISO time"] = end - start
                print(f'SUP K-ISO time: {k_variation_results["SUP K-ISO time"]}')
            
                #%%%%%%%%%%% Supervised classification
                start = time.time()
                L_kiso = Classification(dados_skiso, target, 'SUP K-ISO')
                end = time.time()
                k_variation_results["cls_SUP K-ISO time"] = end - start
                k_variation_results["cls_SUP K-ISO_sc"] = L_kiso[0]
                k_variation_results["cls_SUP K-ISO_avg"] = L_kiso[1]
                k_variation_results["cls_SUP K-ISO_max"] = L_kiso[2]
                
                print(f'cls_SUP K-ISO time: {k_variation_results["cls_SUP K-ISO time"]}')
                
                PlotaDados(dados_skiso, target, f"SUP K-ISO_{dataset_name}_run{run}_k{k}", f"PLS {dataset_name}")

                all_results.append(k_variation_results.copy())

                # Convert dict to DataFrame
                df_current = pd.DataFrame([k_variation_results.copy()])
                
                if os.path.exists(csv_file):
                    # Append without headers
                    df_current.to_csv(csv_file, mode='a', header=False, index=False, sep=';', decimal=',')
                else:
                    # Create file with headers
                    df_current.to_csv(csv_file, index=False, sep=';', decimal=',')

        except Exception as e:
            error_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            k_variation_results["erro"] = f"Exception{e} - Run:{run} - Dataset:{dataset_name} - Timestamp{error_timestamp}"
            
            df_current = pd.DataFrame([k_variation_results.copy()])
            if os.path.exists(csv_file):
                df_current.to_csv(csv_file, mode='a', header=False, index=False, sep=';', decimal=',')
            else:
                df_current.to_csv(csv_file, index=False, sep=';', decimal=',')
            
            print(f"Error processing {dataset_name}: {e}")
