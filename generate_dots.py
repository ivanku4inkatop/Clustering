import random
import matplotlib.pyplot as plt
import numpy as np

def generate_start_dots(seed=None):
    if seed is not None:
        random.seed(seed)

    dots = set()

    while len(dots) < 20:
        x = random.randint(-5000, 5000)
        y = random.randint(-5000, 5000)
        dots.add((x, y))

    return np.array(list(dots))

def find_border_value(coord):
    min_val = max(-100, -5000 - coord)
    max_val = min(100, 5000 - coord)
    return [min_val, max_val]


def generate_dots(num, seed):
    dots = generate_start_dots(seed)
    if seed is not None:
        random.seed(seed)
    dots = dots.tolist()

    while len(dots) < num:
        index = random.randint(0, len(dots) - 1)
        x_value = find_border_value(dots[index][0])
        y_value = find_border_value(dots[index][1])
        x = random.randint(x_value[0], x_value[1])
        y = random.randint(y_value[0], y_value[1])
        dots.append([dots[index][0] + x, dots[index][1] + y])

    return np.array(dots)


def plot_clusters(dots, clusters, title="Cluster Visualization"):
    plt.figure(figsize=(10, 10))

    colors = plt.cm.tab20(np.linspace(0, 1, len(clusters)))
    if len(clusters) > 20:
        colors = plt.cm.hsv(np.linspace(0, 1, len(clusters)))

    for idx, cluster in enumerate(clusters):
        cluster_dots = dots[cluster.dots_list]
        plt.scatter(cluster_dots[:, 0], cluster_dots[:, 1], s=8, color=colors[idx], alpha=0.7, edgecolors='none')
        plt.scatter(cluster.centroid[0], cluster.centroid[1], s=100, color='black', marker='x', linewidths=2)

    plt.title(f"{title} ({len(clusters)} clusters)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()