import generate_dots as gp
import numpy as np
import time


class Cluster:
    def __init__(self, dots_list, centroid):
        self.dots_list = dots_list
        self.centroid = centroid


class ClusterManager:
    def __init__(self, clustering_type, num_dots, seed=None, k=20):
        self.type = clustering_type
        self.k = k
        self.dots_list = gp.generate_dots(num_dots, seed)
        self.clusters = [Cluster(np.array([i]), self.dots_list[i]) for i in range(len(self.dots_list))]
        self.active = np.ones(len(self.dots_list), dtype=bool)
        self.dist_matrix = DistanceMatrix(self)

    def calculate_medoid(self, i):
        cluster_dots = self.dots_list[self.clusters[i].dots_list]
        #Matrix in clusters to find the most central one (very similar to distance matrix and fast enough)
        dist_matrix = np.sum((cluster_dots[:, np.newaxis, :] - cluster_dots[np.newaxis, :, :]) ** 2, axis=2)
        medoid_idx = np.argmin(dist_matrix.sum(axis=1))
        self.clusters[i].centroid = self.dots_list[self.clusters[i].dots_list[medoid_idx]]

    def calculate_centroid(self, i):
        cluster_dots = self.dots_list[self.clusters[i].dots_list]
        self.clusters[i].centroid = np.mean(cluster_dots, axis=0)

    def calculate_center(self, i):
        #m - medoid c - centroid
        if self.type == "m":
            self.calculate_medoid(i)
        elif self.type == "c":
            self.calculate_centroid(i)

    def unite_clusters(self, i, j):
        #Make j cluster inactive and update i one
        self.clusters[i].dots_list = np.concatenate([self.clusters[i].dots_list, self.clusters[j].dots_list])
        self.calculate_center(i)
        self.active[j] = False

    def clustering(self):
        iteration = 0
        start_time = time.time()
        while True:
            active_count = np.sum(self.active)
            print(f"Iteration {iteration}: {np.sum(self.active)} clusters ({(time.time() - start_time):.2f})")

            if active_count <= self.k:
                break

            candidates = self.dist_matrix.find_candidates()
            if candidates is None:
                break
            for i, j in candidates:
                if self.active[i] and self.active[j]:
                    self.unite_clusters(i, j)

            iteration += 1

        final_clusters = [self.clusters[i] for i in range(len(self.dots_list)) if self.active[i]]
        end_time = time.time() - start_time
        print(f"\nEnd: {len(final_clusters)} clusters ({end_time:.2f})")
        gp.plot_clusters(self.dots_list, final_clusters)
        return final_clusters

    def calculate_succeed(self, final_clusters):
        all_ok = True
        clust_dist = 0
        for idx, cluster in enumerate(final_clusters):
            dots = self.dots_list[cluster.dots_list]
            center = cluster.centroid
            avg_dist = np.mean(np.sqrt(np.sum((dots - center) ** 2, axis=1)))
            clust_dist += avg_dist
            if avg_dist > 500:
                all_ok = False
        if all_ok:
            print("Clustering Successful")
        else:
            print("Clustering Failed")
        print(f"Average Distance: {clust_dist / len(final_clusters)}")


class DistanceMatrix:
    def __init__(self, cluster_manager):
        self.cl = cluster_manager

    def find_candidates(self):
        active_indices = np.where(self.cl.active)[0]

        #Number of candidates for each iteration(20% of number active clusters)
        cand_number = max(1, len(active_indices) // 5)

        n_active = len(active_indices)
        k = self.cl.k
        if n_active - cand_number < k:
            cand_number = n_active - k

        centroids = np.array([self.cl.clusters[i].centroid for i in active_indices])

        #diff is difference of all the combinations of clusters(its centroid or medoid)
        diff = centroids[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        #Calculate the distance matrix without root to make it faster
        distance_matrix = np.sum(diff ** 2, axis=2).astype(float)
        #Clear to take less memory
        diff = None
        np.fill_diagonal(distance_matrix, np.inf)

        indices = np.triu_indices(n_active, k=1)
        distances = distance_matrix[indices]
        sorted_idx = np.argsort(distances)

        if len(distances) == 0 or (distances[sorted_idx[0]] >= 500 * 500 and n_active <= k):
            return None

        candidates = []
        #Set for already used inex of clusters
        tabu_set = set()

        for idx in sorted_idx:
            i = active_indices[indices[0][idx]]
            j = active_indices[indices[1][idx]]

            if i not in tabu_set and j not in tabu_set:
                candidates.append((i, j))
                tabu_set.add(i)
                tabu_set.add(j)

                if len(candidates) >= cand_number:
                    break
        if candidates:
            return candidates
        else:
            return None




manager = ClusterManager("c", 20000)
clust = manager.clustering()
manager.calculate_succeed(clust)