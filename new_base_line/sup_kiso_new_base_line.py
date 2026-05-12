#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Supervised K-ISOMAP for dimensionality reduction based metric learning

Python code to reproduce the results of the paper

paramer d variation and gaussian noise 

New baselines added:
    Metric Learning:
        LMNN (Large Margin Nearest Neighbor), 
        NCA (Neighborhood Components Analysis)
    
    Supervised Manifold Learning:
        LFDA (Local Fisher Discriminant Analysis), 
        Supervised LPP
    
    Discriminant Analysis:
        LDE (Local Discriminant Embedding)
        MFA (Marginal Fisher Analysis)
    

"""

# Imports
import time
import warnings
import umap
import numpy as np
import scipy as sp
import networkx as nx
import matplotlib
matplotlib.use('Agg') # Força o backend para salvar arquivos, sem interface gráfica
import matplotlib.pyplot as plt
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from numpy import sqrt
from numpy.linalg import norm
from sklearn import preprocessing
from sklearn import metrics
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import PLSRegression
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
import pandas as pd
import os
import datetime
from metric_learn import NCA, LMNN, LFDA # pip install metric-learn
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import Isomap
from sklearn.decomposition import PCA

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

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

def SupervisedLPP(X, y, n_components=2, k=5):
    """
    Supervised Locality Preserving Projection
    """
    n = X.shape[0]

    # Build supervised k-NN graph (same-class neighbors only)
    knn = sknn.NearestNeighbors(n_neighbors=k)
    knn.fit(X)
    distances, indices = knn.kneighbors(X)

    W = np.zeros((n, n))

    for i in range(n):
        for j in indices[i]:
            if y[i] == y[j]:
                W[i, j] = 1
                W[j, i] = 1

    D = np.diag(W.sum(axis=1))
    L = D - W

    eps = 1e-6
    XTX = X.T @ D @ X + eps * np.eye(X.shape[1])
    XTLX = X.T @ L @ X

    # Solve generalized eigenvalue problem
    eigvals, eigvecs = sp.linalg.eigh(XTLX, XTX)

    idx = np.argsort(eigvals)
    Wproj = eigvecs[:, idx[:n_components]]

    return sanitize_output(X @ Wproj)

def LDE(X, y, n_components=2, k=5):
    """
    Local Discriminant Embedding (LDE)
    """

    n = X.shape[0]

    # kNN global
    #knn = sknn.NearestNeighbors(n_neighbors=k)
    knn = sknn.NearestNeighbors(n_neighbors=k+1)
    knn.fit(X)
    distances, indices = knn.kneighbors(X)

    Ww = np.zeros((n, n))  # within-class graph
    Wb = np.zeros((n, n))  # between-class graph

    for i in range(n):
        #for j in indices[i]:
        for j in indices[i][1:]:
            if y[i] == y[j]:
                Ww[i, j] = 1
                Ww[j, i] = 1
            else:
                Wb[i, j] = 1
                Wb[j, i] = 1

    Dw = np.diag(Ww.sum(axis=1))
    Db = np.diag(Wb.sum(axis=1))

    Lw = Dw - Ww
    Lb = Db - Wb

    eps = 1e-6
    A = X.T @ Lb @ X
    B = X.T @ Lw @ X + eps * np.eye(X.shape[1])

    eigvals, eigvecs = sp.linalg.eigh(A, B)

    idx = np.argsort(eigvals)[::-1]
    Wproj = eigvecs[:, idx[:n_components]]

    return sanitize_output(X @ Wproj)

def MFA(X, y, n_components=2, k1=5, k2=5):
    """
    Marginal Fisher Analysis (MFA)
    """

    n = X.shape[0]

    #knn = sknn.NearestNeighbors(n_neighbors=max(k1, k2))
    knn = sknn.NearestNeighbors(n_neighbors=n-1)
    
    knn.fit(X)
    distances, indices = knn.kneighbors(X)

    Ww = np.zeros((n, n))
    Wb = np.zeros((n, n))

    for i in range(n):
        count_w = 0
        count_b = 0

        for j in indices[i]:
            if y[i] == y[j] and count_w < k1:
                Ww[i, j] = 1
                Ww[j, i] = 1
                count_w += 1

            if y[i] != y[j] and count_b < k2:
                Wb[i, j] = 1
                Wb[j, i] = 1
                count_b += 1

    Dw = np.diag(Ww.sum(axis=1))
    Db = np.diag(Wb.sum(axis=1))

    Lw = Dw - Ww
    Lb = Db - Wb

    eps = 1e-6
    A = X.T @ Lb @ X
    B = X.T @ Lw @ X + eps * np.eye(X.shape[1])

    eigvals, eigvecs = sp.linalg.eigh(A, B)

    idx = np.argsort(eigvals)[::-1]
    Wproj = eigvecs[:, idx[:n_components]]

    return sanitize_output(X @ Wproj)

def sanitize_output(X_projected):
    """remove NaNs/Infs"""
    X_projected = np.asanyarray(X_projected).real
    X_projected = np.nan_to_num(X_projected, nan=0.0, posinf=1e10, neginf=-1e10)
    
    if X_projected.shape[0] > 1:
        scaler = StandardScaler()
        X_projected = scaler.fit_transform(X_projected)
    return X_projected

def add_gaussian_noise(data, noise_level=0.01):
    """
    Adds Gaussian noise to the data.
    noise_level: percentage of the mean standard deviation of the data (e.g., 0.05 = 5%)
    """
    if noise_level <= 0:
        return data
    
    sigma = noise_level * np.std(data, axis=0)
    noise = np.random.normal(0, sigma, data.shape)
    return data + noise

# SK-ISOMAP implementation
def SK_Isomap(dados, k, d_variation, target):
    """ 
        Optimized version that returns multiple embeddings for different values ​​of d. 
        d_variation: Variation of integers to parameter d
    """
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
            Wpca = maiores_autovetores  # Eigenvectors in the columns
            matriz_pcs[i, :, :] = Wpca
    # Defines the patch-based matrix (graph)
    B = A.copy()
    for i in range(n):
        for j in range(n):
            if B[i, j] > 0:
                delta = norm(matriz_pcs[i, :, :] - matriz_pcs[j, :, :], axis=0)
                if target[i] == target[j]:
                    B[i, j] = min(delta)
                else:
                    B[i, j] = sum(delta)
    # Computes geodesic distances in B
    G = nx.from_numpy_array(B)
    D = nx.floyd_warshall_numpy(G)  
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
    lambdas_all = lambdas[indices]
    alphas_all = alphas[:, indices]
    
    outputs = {}
    for d_item in d_variation:
        # Ensure that we don't try to encompass more dimensions than exist
        d = min(d_item, len(lambdas_all))
        
        # Select the d largest eigenvectors
        lambdas = lambdas_all[0:d]
        alphas = alphas_all[:, 0:d]
        # Computes the intrinsic coordinates
        outputs[d] = alphas*np.sqrt(lambdas)
        
    return outputs

# Train and test eight different supervised classifiers
def Classification(dados, target, method):
    lista = []
    # 50% for training and 50% for testing
    X_train, X_test, y_train, y_test = train_test_split(dados.real, target, test_size=0.5, random_state=42, stratify=target)
    
    #scaler = StandardScaler()
    #X_train = scaler.fit_transform(X_train)
    #X_test = scaler.transform(X_test)

    # KNN
    neigh = KNeighborsClassifier(n_neighbors=5)
    neigh.fit(X_train, y_train) 
    pred = neigh.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # SMV
    svm = SVC(gamma='auto')
    svm.fit(X_train, y_train) 
    pred = svm.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    pred = nb.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # Decision Tree
    dt = DecisionTreeClassifier(random_state=0)
    dt.fit(X_train, y_train)
    pred = dt.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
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
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # MPL classifier
    mpl = MLPClassifier(hidden_layer_sizes=(100,), activation='logistic', max_iter=1000)
    mpl.fit(X_train, y_train)
    pred = mpl.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # Gaussian Process
    gpc = GaussianProcessClassifier()
    gpc.fit(X_train, y_train)
    pred = gpc.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
    lista.append(acc)
    # Random Forest Classifier
    rfc = RandomForestClassifier()
    rfc.fit(X_train, y_train)
    pred = rfc.predict(X_test)
    #acc = balanced_accuracy_score(pred, y_test)
    acc = balanced_accuracy_score(y_test, pred)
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
    
    
    # --------------------------------------------------
    # R^d -> R^2 projection (visualization step)
    # --------------------------------------------------
    if dados.shape[1] > 2:
        pca = PCA(n_components=2, random_state=42)
        dados_centered = dados - np.mean(dados, axis=0)
        dados_plot = pca.fit_transform(dados_centered)

    elif dados.shape[1] == 2:
        dados_plot = dados

    elif dados.shape[1] == 1:
        # artificial 2D embedding
        dados_plot = np.column_stack(
            (np.arange(dados.shape[0]), dados[:, 0])
        )
    else:
        raise ValueError("Input data must have at least 1 dimension.")
    
    if dados.shape[1] > 2:
        var_explained = pca.explained_variance_ratio_.sum()
    else:
        var_explained = 1.0
    
    
    plt.figure()
    for i in range(nclass):
        indices = np.where(rotulos==i)[0]
        cor = cores[i]
        #plt.scatter(dados[indices, 0], dados[indices, 1], c=cor, alpha=0.4, marker='.')
        if dados_plot.shape[1] >= 2:  # tem pelo menos 2 colunas
            plt.scatter(dados_plot[indices, 0], dados_plot[indices, 1], c=cor, alpha=0.4, marker='.')
        elif dados_plot.shape[1] == 1:  # só 1 coluna
            plt.scatter(range(len(indices)), dados_plot[indices, 0], c=cor, alpha=0.4, marker='.')
        else:
            raise ValueError("O array 'dados_plot' não tem colunas suficientes para o scatter.")
    
    nome_arquivo = metodo + '.png'
    save_path = os.path.join(img_dir, f"{nome_arquivo}")
    
    #plt.title(img_title +' clusters')
    plt.title(f"{img_title} clusters (PCA var={var_explained:.2f})")
    #plt.axis('equal')
    #plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.clf()
    plt.close('all')

def min_class_size(y):
    _, counts = np.unique(y, return_counts=True)
    return counts.min()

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
    # ("zoo", 1),
    # ("glass", 1),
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
num_runs = 10
d_variation = [2, 3, 4, 5, 10, 20]

base_dir = os.path.dirname(os.path.abspath(__file__))
files_dir = os.path.join(base_dir, "files")
os.makedirs(files_dir, exist_ok=True)
csv_file = os.path.join(files_dir, "new_baseline_and_d_variation_results_all_datasets.csv")

img_dir = os.path.join(base_dir, "img")
os.makedirs(img_dir, exist_ok=True)

for run in range(1, num_runs + 1):
    
    current_noise = (run - 1) * 0.10
    
    for dataset_name, v in datasets:
        try:
            print(f"\nProcessing {dataset_name}...")
            
            # data base file init
            execution_time = {}
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            if dataset_name == 'digits':
                X = skdata.load_digits()
            else:
                X = skdata.fetch_openml(name=dataset_name, version=v)
        
            dados = X['data']
            target = X['target']
            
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
            
            n = dados.shape[0]
            m = dados.shape[1]
            c = len(np.unique(target))

            # Treat categorical features
            if not isinstance(dados, np.ndarray):
                cat_cols = dados.select_dtypes(['category']).columns
                dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
                dados = dados.to_numpy()
            le = LabelEncoder()
            le.fit(target)
            target = le.transform(target)

            # Number of neighbors
            nn = round(sqrt(n))     # Número de vizinhos = raiz quadrada de n
            print()
            print('Number of samples (n): ', n)
            print('Number of features (m): ', m)
            print('Number of classes (c): ', c)
            print('Number of Neighbors in k-NN graph (k): ', nn)
            print()
            # print('Press enter to continue...')
            # input()
            
            # fill data base file
            execution_time["Timestamp"] = timestamp
            execution_time["dataset_name"] = dataset_name
            execution_time["run_time"] = run
            execution_time["n_samples"] = n
            execution_time["n_features"] = m
            execution_time["n_classes"] = c
            execution_time["nn"] = nn
            execution_time["noise_level"] = current_noise

            # Data standardization (to deal with variables having different units/scales)
            dados = preprocessing.scale(dados)
            
            dados = add_gaussian_noise(dados, noise_level=current_noise)
            print(f"Run {run}: Processando {dataset_name} com {current_noise*100:.0f}% de ruído...")

            execution_time["noise_level"] = current_noise
            
            #%%%%%%%%%%%%% PLS
            start = time.time()
            model = PLSRegression(n_components=2)
            dados_pls = model.fit_transform(dados, y=target)
            end = time.time()
            execution_time["PLS"] = end - start
            print(f'PLS time: {execution_time["PLS"]}')

            #%%%%%%%%%%%% UMAP
            start = time.time()
            model = umap.UMAP(n_components=2, random_state=42)
            dados_umap = model.fit_transform(dados, y=target)
            end = time.time()
            execution_time["UMAP"] = end - start
            print(f'UMAP time: {execution_time["UMAP"]}')

            #%%%%%%%%%%%%% Supervised PCA
            start = time.time()
            dados_suppca = SupervisedPCA(dados, target, 2)
            dados_suppca = dados_suppca.T
            end = time.time()
            execution_time["PCA"] = end - start
            print(f'PCA time: {execution_time["PCA"]}')

            #%%%%%%%%%%%% LDA
            start = time.time()
            if c > 2:
                model = LinearDiscriminantAnalysis(n_components=2)
            else:
                model = LinearDiscriminantAnalysis(n_components=1)
            dados_lda = model.fit_transform(dados, target)
            end = time.time()
            execution_time["LDA"] = end - start
            print(f'LDA time: {execution_time["LDA"]}')
            
            # %%%%%%%%%%%% NCA
            start = time.time()
            model_nca = NCA(n_components=2, random_state=42)
            dados_nca = model_nca.fit_transform(dados, target)
            dados_nca = sanitize_output(dados_nca)
            execution_time["NCA"] = time.time() - start
            L_nca = Classification(dados_nca, target, 'NCA')
            execution_time["cls_NCA_max"] = L_nca[2]
            
            # %%%%%%%%%%%% LMNN
            min_size = min_class_size(target)
            safe_k = max(1, min(3, min_size - 1))

            start = time.time()
            model_lmnn = LMNN(n_neighbors=safe_k)
            model_lmnn.fit(dados, target)
            dados_lmnn = model_lmnn.transform(dados) # Resultado é (n, m)
            dados_lmnn_2d = myPCA(dados_lmnn, 2).real.T 
            dados_lmnn_2d = sanitize_output(dados_lmnn_2d)
            execution_time["LMNN"] = time.time() - start
            L_lmnn = Classification(dados_lmnn_2d, target, 'LMNN')
            execution_time["cls_LMNN_max"] = L_lmnn[2]
            
            #%%%%%%%%%%%% LFDA (Local Fisher Discriminant Analysis)
            start = time.time()
            model_lfda = LFDA(n_components=2, k=nn)
            dados_lfda = model_lfda.fit_transform(dados, target)
            dados_lfda = sanitize_output(dados_lfda)
            execution_time["LFDA"] = time.time() - start

            L_lfda = Classification(dados_lfda, target, 'LFDA')
            execution_time["cls_LFDA_sc"] = L_lfda[0]
            execution_time["cls_LFDA_avg"] = L_lfda[1]
            execution_time["cls_LFDA_max"] = L_lfda[2]

            print(f'LFDA time: {execution_time["LFDA"]}')
            
            #%%%%%%%%%%%% Supervised LPP
            start = time.time()
            dados_slpp = SupervisedLPP(dados, target, n_components=2, k=nn)
            execution_time["SLPP"] = time.time() - start

            L_slpp = Classification(dados_slpp, target, 'SLPP')
            execution_time["cls_SLPP_sc"] = L_slpp[0]
            execution_time["cls_SLPP_avg"] = L_slpp[1]
            execution_time["cls_SLPP_max"] = L_slpp[2]

            print(f'SLPP time: {execution_time["SLPP"]}')
            
            
            # %%%%%%%%%%%% LDE
            start = time.time()
            dados_lde = LDE(dados, target, n_components=2, k=nn)
            execution_time["LDE"] = time.time() - start

            L_lde = Classification(dados_lde, target, 'LDE')
            execution_time["cls_LDE_sc"] = L_lde[0]
            execution_time["cls_LDE_avg"] = L_lde[1]
            execution_time["cls_LDE_max"] = L_lde[2]

            print(f'LDE time: {execution_time["LDE"]}')

            # %%%%%%%%%%%% MFA
            start = time.time()
            dados_mfa = MFA(dados, target, n_components=2, k1=nn, k2=nn)
            execution_time["MFA"] = time.time() - start

            L_mfa = Classification(dados_mfa, target, 'MFA')
            execution_time["cls_MFA_sc"] = L_mfa[0]
            execution_time["cls_MFA_avg"] = L_mfa[1]
            execution_time["cls_MFA_max"] = L_mfa[2]

            print(f'MFA time: {execution_time["MFA"]}')


            # ISOMAP
            start = time.time()
            iso = Isomap(
                n_neighbors=nn,
                n_components=2,
                metric="euclidean",           # regular Isomap
                path_method="auto",
                neighbors_algorithm="auto",
            )
            dados_iso = iso.fit_transform(np.asarray(dados, dtype=float))
            end = time.time()
            execution_time["ISO"] = end - start
            print(f'ISO time: {execution_time["ISO"]:.4f}s')
            
            
            # SK-ISOMAP
            start = time.time()
            dados_skiso = SK_Isomap(dados, nn, d_variation, target)
            end = time.time()
            execution_time["SUP K-ISO"] = end - start
            print(f'SUP K-ISO time: {execution_time["SUP K-ISO"]}')

        
            #%%%%%%%%%%% Supervised classification
            start = time.time()
            L_pls = Classification(dados_pls[0], target, 'PLS')
            end = time.time()
            execution_time["cls_PLS"] = end - start
            execution_time["cls_PLS_sc"] = L_pls[0]
            execution_time["cls_PLS_avg"] = L_pls[1]
            execution_time["cls_PLS_max"] = L_pls[2]
            print(f'cls_PLS time: {execution_time["cls_PLS"]}')
            
            start = time.time()
            L_umap = Classification(dados_umap, target, 'S-UMAP')
            end = time.time()
            execution_time["cls_S-UMAP"] = end - start
            execution_time["cls_S-UMAP_sc"] = L_umap[0]
            execution_time["cls_S-UMAP_avg"] = L_umap[1]
            execution_time["cls_S-UMAP_max"] = L_umap[2]
            print(f'cls_S-UMAP time: {execution_time["cls_S-UMAP"]}')
            
            start = time.time()
            L_suppca = Classification(dados_suppca.real, target, 'SUP PCA')
            end = time.time()
            execution_time["cls_SUP PCA"] = end - start
            execution_time["cls_SUP PCA_sc"] = L_suppca[0]
            execution_time["cls_SUP PCA_avg"] = L_suppca[1]
            execution_time["cls_SUP PCA_max"] = L_suppca[2]
            print(f'cls_SUP PCA time: {execution_time["cls_SUP PCA"]}')
            
            
            #%%%%%%%%%% LDA
            start = time.time()
            L_lda = Classification(dados_lda, target, 'LDA')
            end = time.time()
            execution_time["cls_LDA"] = end - start
            execution_time["cls_LDA_sc"] = L_lda[0]
            execution_time["cls_LDA_avg"] = L_lda[1]
            execution_time["cls_LDA_max"] = L_lda[2]
            print(f'cls_LDA time: {execution_time["cls_LDA"]}')
    
            #%%%%%%%%%% Regular ISOMAP
            start = time.time()
            L_iso = Classification(dados_iso, target, 'ISO')
            end = time.time()
            execution_time["cls_ISO time"] = end - start
            execution_time["cls_ISO_sc"] = L_iso[0]
            execution_time["cls_ISO_avg"] = L_iso[1]
            execution_time["cls_ISO_max"] = L_iso[2]
            
            print(f'cls_ISO time: {execution_time["cls_ISO time"]}')
            
            PlotaDados(dados_iso, target, f"ISO_{dataset_name}_run{run}_k{nn}_iso_noise{current_noise}", f"ISO {dataset_name}")
            PlotaDados(dados_pls[0], target, f"PLS_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"PLS {dataset_name}")
            PlotaDados(dados_umap, target, f"S-UMAP_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"S-UMAP {dataset_name}")
            PlotaDados(dados_suppca, target, f"SUP PCA_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"SUP PCA {dataset_name}")
            PlotaDados(dados_lda, target, f"LDA_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"LDA {dataset_name}")
            
            PlotaDados(dados_lfda, target, f"LFDA_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"LFDA {dataset_name}")
            PlotaDados(dados_slpp, target, f"SLPP_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"SLPP {dataset_name}")
            PlotaDados(dados_lde, target, f"LDE_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"LDE {dataset_name}")
            PlotaDados(dados_mfa, target, f"MFA_{dataset_name}_run{run}_k{nn}_noise{current_noise}", f"MFA {dataset_name}")
            
            #%%%%%%%%%% d variation on SK-ISOMAP
            for d in d_variation:
                start = time.time()
                L_kiso = Classification(dados_skiso[d], target, 'SUP K-ISO')
                end = time.time()
                execution_time[f"cls_SUP K-ISO_d{d}"] = end - start
                execution_time[f"cls_SUP K-ISO_d{d}_sc"] = L_kiso[0]
                execution_time[f"cls_SUP K-ISO_d{d}_avg"] = L_kiso[1]
                execution_time[f"cls_SUP K-ISO_d{d}_max"] = L_kiso[2]
                print(f'cls_SUP K-ISO time: {execution_time[f"cls_SUP K-ISO_d{d}"]}')
                
                PlotaDados(dados_skiso[d], target, f"SUP K-ISO_{dataset_name}_run{run}_k{nn}_d{d}_noise{current_noise}", f"SUP K-ISO {dataset_name} d{d}")
            
            all_results.append(execution_time)

            # Convert dict to DataFrame
            df_current = pd.DataFrame([execution_time])
            
            if os.path.exists(csv_file):
                # Append without headers
                df_current.to_csv(csv_file, mode='a', header=False, index=False, sep=';', decimal=',')
            else:
                # Create file with headers
                df_current.to_csv(csv_file, index=False, sep=';', decimal=',')

        except Exception as e:
            error_timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            execution_time["erro"] = f"Exception{e} - Run:{run} - Dataset:{dataset_name} - Timestamp{error_timestamp}"
            
            df_current = pd.DataFrame([execution_time])
            if os.path.exists(csv_file):
                df_current.to_csv(csv_file, mode='a', header=False, index=False, sep=';', decimal=',')
            else:
                df_current.to_csv(csv_file, index=False, sep=';', decimal=',')
            
            print(f"Error processing {dataset_name}: {e}")
