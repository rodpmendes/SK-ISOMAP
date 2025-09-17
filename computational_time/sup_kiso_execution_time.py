#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Supervised K-ISOMAP for dimensionality reduction based metric learning

Python code to reproduce the results of the paper

"""

# Imports
import time
import warnings
import umap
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
import time
import pandas as pd
import os
import datetime

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

def estimate_k_nonparam(dados, max_k=50):
    """
    Estimates k using non-parametric elbow on distances.
    Args:
        dados: numpy array
        max_k: maximum number of neighbors
    Returns:
        k_np: estimated k
    """
    n = dados.shape[0]
    nbrs = sknn.NearestNeighbors(n_neighbors=max_k).fit(dados)
    distances, _ = nbrs.kneighbors(dados)
    mean_dist = np.mean(distances[:, 1:], axis=0)  # ignore self-distance
    # Elbow detection: choose k where increase stabilizes
    diffs = np.diff(mean_dist)
    k_np = np.argmax(diffs < np.percentile(diffs, 25)) + 1
    return max(2, k_np)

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
def SK_Isomap(dados, k, d, target):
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


datasets = [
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


all_results = []
num_runs = 10

base_dir = os.path.dirname(os.path.abspath(__file__))
files_dir = os.path.join(base_dir, "files")
os.makedirs(files_dir, exist_ok=True)
csv_file = os.path.join(files_dir, "execution_times_all_datasets.csv")

img_dir = os.path.join(base_dir, "img")
os.makedirs(img_dir, exist_ok=True)

for run in range(1, num_runs + 1):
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
            k_np = estimate_k_nonparam(dados, max_k=100)
            nn = k_np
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

            # Data standardization (to deal with variables having different units/scales)
            dados = preprocessing.scale(dados)
            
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
            
            # SK-ISOMAP
            start = time.time()
            dados_skiso = SK_Isomap(dados, nn, 2, target)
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
            
            start = time.time()
            L_lda = Classification(dados_lda, target, 'LDA')
            end = time.time()
            execution_time["cls_LDA"] = end - start
            execution_time["cls_LDA_sc"] = L_lda[0]
            execution_time["cls_LDA_avg"] = L_lda[1]
            execution_time["cls_LDA_max"] = L_lda[2]
            print(f'cls_LDA time: {execution_time["cls_LDA"]}')

            start = time.time()
            L_kiso = Classification(dados_skiso, target, 'SUP K-ISO')
            end = time.time()
            execution_time["cls_SUP K-ISO"] = end - start
            execution_time["cls_SUP K-ISO_sc"] = L_kiso[0]
            execution_time["cls_SUP K-ISO_avg"] = L_kiso[1]
            execution_time["cls_SUP K-ISO_max"] = L_kiso[2]
            print(f'cls_SUP K-ISO time: {execution_time["cls_SUP K-ISO"]}')
            
            PlotaDados(dados_pls[0], target, f"PLS_{dataset_name}_run{run}_k{nn}", f"PLS {dataset_name}")
            PlotaDados(dados_umap, target, f"S-UMAP_{dataset_name}_run{run}_k{nn}", f"S-UMAP {dataset_name}")
            PlotaDados(dados_suppca, target, f"SUP PCA_{dataset_name}_run{run}_k{nn}", f"SUP PCA {dataset_name}")
            PlotaDados(dados_lda, target, f"LDA_{dataset_name}_run{run}_k{nn}", f"LDA {dataset_name}")
            PlotaDados(dados_skiso, target, f"SUP K-ISO_{dataset_name}_run{run}_k{nn}", f"SUP K-ISO {dataset_name}")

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
