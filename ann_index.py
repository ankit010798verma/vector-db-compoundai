import numpy as np
import os
from joblib import dump, load
from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans

def save_index(index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump(index, path)

def load_index(path):
    if os.path.exists(path):
        print(f"Successfully load trained index from {path}.")
        return load(path)
    else:
        print("No trained index locally.")
        return None

def euclidean_distance_func(X, Y):
    """
    Compute the Euclidean distance between two vectors X and Y.

    Parameters:
    X: the first vector
    Y: the second vector

    Return The squared Euclidean distance between the two vectors.
    """
    
    # TODO-[Warm up]: implement distance function
    return np.sum((X - Y) ** 2)

def do_query(query, vecs, k, distance_func = euclidean_distance_func):
    """
    Perform a query to find the k nearest vectors to the given query vector

    Parameters:
    query: The query vector, which is a 1D numpy array (128,)
    vecs: The database of vectors to search through
    k: The number of nearest vectors to return
    distance_func(optional): The distance function to use for measuring vector similarity (default is Euclidean distance)

    Returns:
    A tuple containing:
        sorted_distances: The distances to the k nearest vectors. For exmaple, [0.1, 0.2, 0.3]
        sorted_indices: The position of the nearest vectors in passing argument `vecs`. For example, [1, 3, 2]
    """

    # TODO-[Warm up]: implement query function
    distances = np.array([
        distance_func(query, vec) for vec in vecs
    ])

    I = np.argsort(distances)[:k]
    D = distances[I]
    
    return D, I

class MyIndexFlat:
    def __init__(self):
        self._trained = False
        
        # index
        self.base = None

    def train(self, base):
        """
        Train the index. In flat index we just use base itself as index
        """
        self._trained = True
        self.base = base.copy()
    
    def search(self, query, k=5):
        """
        Parameters:
        query: The query vector, which is a 1D numpy array (128,)
        k: The number of nearest neighbors to return

        Returns:
        [D, I]:
            - D: The distances to the k nearest vectors
            - I: The indices of the k nearest vectors in real dataset
        """

        # TODO-[Part 1]: your code here
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        D, I = do_query(query, self.base, k)

        return D, I
    
    def insert(self, new_vecs):
        """
        Insert new vectors to index
        """
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        self.base = np.vstack((self.base, new_vecs))

class MyIndexIVF:
    def __init__(self):
        self._trained = False

        self.base = None

        self.centroids = None
        self.inverted_lists = {}
        # TODO-[Part 2]: add fields if you need
    
    def train(self, base, nclusters):
        """
        Train index. Clustering dataset

        Parameter:
        nclusters: the number of cluster partitioned
        """
        
        self._trained = True
        self.base = base.copy()

        self.base = base.copy()

        kmeans = KMeans(n_clusters=nclusters, random_state=42)
        kmeans.fit(self.base)

        self.centroids = kmeans.cluster_centers_
        labels = kmeans.labels_

        self.inverted_lists = {
            i: [] for i in range(nclusters)
        }

        for idx, label in enumerate(labels):
            self.inverted_lists[label].append(idx)

        self._trained = True

    def search(self, query, k=1, nprobe=8):
        """
        Parameters:
        query: The query vector, which is a 1D numpy array (128,)
        k: The number of nearest neighbors to return
        nprobe: The number of nearest cluster to search

        Returns:
        [D, I]:
            - D: The distances to the k nearest vectors
            - I: The indices of the k nearest vectors in real dataset
        """
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        # TODO-[Part 2]: your code here
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        _, cluster_ids = do_query(query, self.centroids, nprobe)

        candidate_ids = []

        for cluster_id in cluster_ids:
            candidate_ids.extend(self.inverted_lists[cluster_id])

        candidate_ids = np.array(candidate_ids, dtype=int)

        candidates = self.base[candidate_ids]

        D, I = do_query(query, candidates, k)

        I = candidate_ids[I]

        return D, I    
    
    def insert(self, new_vecs):
        """
        Insert new vectors to index
        """
        if not self._trained:
            raise ValueError("dataset should be trained first!")
        
        # TODO-[Part 2]: your code here

        if not self._trained:
            raise ValueError("dataset should be trained first!")

        start_idx = len(self.base)

        self.base = np.vstack((self.base, new_vecs))

        for i, vec in enumerate(new_vecs):
            _, I = do_query(vec, self.centroids, 1)
            cluster_id = I[0]
            self.inverted_lists[cluster_id].append(start_idx + i)

class MyIndexPQ:
    """
    Fields:
    m: The number of sub-vectors the original vector will be divided into
    d: The dimension of each sub-vector
    codes: Encoded vector (you shouldn't store original vector in IndexPQ)
    """
    def __init__(self, m):
        self.m = m
        self._trained = False

        self.d = None
        self.codes = None
        self.codes = None
        self.codebooks = None
        # TODO-[Part 3]: add fields if you need

    def _split_vector(self, vec):
        """
        Split vector to m sub-vectors

        Return:
        sub-vector: spiitted vector
        """
        # TODO-[Part 3]: implement _split_vector
        subvec = vec.reshape(self.m, self.d)
        return subvec

    def train(self, base, nbits):
        """
        Train index. Including generating encoded vectors

        Parameters:
        nbits: controls how many clusters each sub-vector will be partitioned into
        """

        # TODO-[Part 3]: your code here
        N, D = base.shape

        self.d = D // self.m
        nclusters = 2 ** nbits

        self.codebooks = np.zeros(
            (self.m, nclusters, self.d),
            dtype=np.float32
        )

        self.codes = np.zeros(
            (N, self.m), dtype=np.uint8
        )

        for i in range(self.m):

            subvectors = base[:, i*self.d:(i+1)*self.d]

            kmeans = KMeans(
                n_clusters=nclusters, random_state=42
            )
            kmeans.fit(subvectors)

            self.codebooks[i] = kmeans.cluster_centers_
            self.codes[:, i] = kmeans.labels_

        self._trained = True
    
    def search(self, query, k=1):
        """
        Parameters:
        query: The query vector, which is a 1D numpy array (128,)
        k: The number of nearest neighbors to return

        Returns:
        [D, I]:
            - D: The distances to the k nearest vectors
            - I: The indices of the k nearest vectors in real dataset
        """
        # TODO-[Part 4]: your code here
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        query_subvecs = self._split_vector(query)

        distances = np.zeros(
            len(self.codes), dtype=np.float32
        )

        for i in range(self.m):

            lookup = np.sum(
                (self.codebooks[i] - query_subvecs[i])**2,
                axis=1
            )

            distances += lookup[self.codes[:, i]]

        I = np.argsort(distances)[:k]
        D = distances[I]

        return D, I
    
    def insert(self, new_vecs):
        """
        Insert new vectors to index
        """
        if not self._trained:
            raise ValueError("dataset should be trained first!")

        # TODO-[Part 4]: your code here
        new_codes = np.zeros(
        (len(new_vecs), self.m), dtype=np.uint8
        )

        for j, vec in enumerate(new_vecs):

            subvectors = self._split_vector(vec)

            for i in range(self.m):

                _, I = do_query(
                    subvectors[i], self.codebooks[i], 1
                )

                new_codes[j, i] = I[0]

        self.codes = np.vstack((self.codes, new_codes))