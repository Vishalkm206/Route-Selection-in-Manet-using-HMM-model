import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from hmmlearn import hmm

def initialize_graph(num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if random.random() < 0.3:
                G.add_edge(i, j, signal_strength=random.randint(-150, -50), delay=random.randint(1, 100), throughput=random.uniform(100,3048 ))
    return G

def generate_synthetic_data(n_samples):
    signal_strength = np.random.uniform(-150, -50, size=n_samples)
    delay = np.random.uniform(1, 100, size=n_samples)
    throughput = np.random.uniform(100, 3048, size=n_samples)
    data = np.column_stack([signal_strength, delay, throughput])
    states = np.zeros(n_samples)
    states[delay > 60] = 2
    states[throughput < 1024] = 2
    states[(delay <= 60) & (throughput >=1024)] = 0
    states[(delay <= 60) & (throughput < 1024)] = 1
    return data, states

def initialize_hmm():
    X, y = generate_synthetic_data(10000)
    hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=10000)
    hmm_model.fit(X)
    return hmm_model

def evaluate_link_quality(hmm_model, signal_strength, delay, throughput):
    observation = np.array([[signal_strength, delay, throughput]])
    state = hmm_model.predict(observation)[0]
    return state

def hmm_find_best_route(G, src, dst, hmm_model):
    all_paths = list(nx.all_simple_paths(G, src, dst, cutoff=3))
    best_path = None
    best_score = float('-inf')
    for path in all_paths:
        total_score = 0
        total_hops = len(path) - 1
        total_throughput = float('inf')
        total_delay = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            signal_strength = G[u][v]['signal_strength']
            delay = G[u][v]['delay']
            throughput = G[u][v]['throughput']
            state = evaluate_link_quality(hmm_model, signal_strength, delay, throughput)
            score_map = {0: 2, 1: 1, 2: -2}
            total_score += score_map[state]
            total_delay += delay
            total_throughput = min(total_throughput, throughput)
        path_weight = (total_score + total_throughput - total_hops) / total_hops
        if path_weight > best_score:
            best_score = path_weight
            best_path = path
    return best_path, best_score, total_throughput, total_delay, total_hops

def aodv_find_best_route(G, src, dst):
    try:
        path = nx.shortest_path(G, source=src, target=dst, weight='delay')
        total_delay = sum(G[path[i]][path[i+1]]['delay'] for i in range(len(path) - 1))
        total_throughput = min(G[path[i]][path[i+1]]['throughput'] for i in range(len(path) - 1))
        return path, len(path) - 1, total_throughput, total_delay
    except nx.NetworkXNoPath:
        return None, float('inf'), 0, float('inf')

def run_simulation(num_simulations, num_nodes):
    hmm_metrics = {'throughput': [], 'delay': [], 'hops': [], 'overhead': []}
    aodv_metrics = {'throughput': [], 'delay': [], 'hops': [], 'overhead': []}
    for _ in range(num_simulations):
        G = initialize_graph(num_nodes)
        hmm_model = initialize_hmm()
        src, dst = 0, num_nodes - 1
        best_route, _, hmm_throughput, hmm_delay, hmm_hops = hmm_find_best_route(G, src, dst, hmm_model)
        aodv_route, aodv_hops, aodv_throughput, aodv_delay = aodv_find_best_route(G, src, dst)
        hmm_metrics['throughput'].append(hmm_throughput)
        hmm_metrics['delay'].append(hmm_delay)
        hmm_metrics['hops'].append(hmm_hops)
        hmm_metrics['overhead'].append(len(G.edges))
        aodv_metrics['throughput'].append(aodv_throughput)
        aodv_metrics['delay'].append(aodv_delay)
        aodv_metrics['hops'].append(aodv_hops)
        aodv_metrics['overhead'].append(len(G.edges))
    return hmm_metrics, aodv_metrics

def plot_separate_comparisons(hmm_metrics, aodv_metrics):
    metrics = ['throughput', 'delay', 'hops', 'overhead']
    for metric in metrics:
        plt.figure(figsize=(15, 5))
        plt.plot(hmm_metrics[metric], label='HMM')
        plt.plot(aodv_metrics[metric], label='AODV')
        plt.xlabel("Simulation Runs")
        plt.ylabel(metric.capitalize())
        plt.title(f"{metric.capitalize()} Comparison")
        plt.legend()
        plt.show()
    
    # Bar Graph Comparison
    avg_hmm = [np.mean(hmm_metrics[m]) for m in metrics]
    avg_aodv = [np.mean(aodv_metrics[m]) for m in metrics]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, avg_hmm, width, label='HMM')
    ax.bar(x + width/2, avg_aodv, width, label='AODV')
    ax.set_xlabel("Metrics")
    ax.set_ylabel("Average Value")
    ax.set_title("HMM vs AODV - Average Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    plt.show()

num_simulations = 100
num_nodes = 50
hmm_metrics, aodv_metrics = run_simulation(num_simulations, num_nodes)
plot_separate_comparisons(hmm_metrics, aodv_metrics)
