import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from hmmlearn import hmm

# Initialize graph with basic structure (no initial values for metrics)
def initialize_graph(num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if random.random() < 0.2:  # Random probability of connection between nodes
                G.add_edge(i, j)
    return G

# Generate synthetic data as before (this will be used for HMM model)
def generate_synthetic_data(n_samples):
    signal_strength = np.random.uniform(0, 100, size=n_samples)
    delay = np.random.uniform(1, 1000, size=n_samples)
    throughput = np.random.uniform(1, 100, size=n_samples)
    data = np.column_stack([signal_strength, delay, throughput])
    states = np.zeros(n_samples)
    states[delay > 100] = 2
    states[throughput < 20] = 2
    states[(delay <= 100) & (throughput >= 20)] = 0
    states[(delay <= 100) & (throughput < 20)] = 1
    return data, states

# Initialize HMM model
def initialize_hmm():
    X, _ = generate_synthetic_data(1000)
    hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=10000)
    hmm_model.fit(X)
    return hmm_model

# Predict link quality (state) using HMM model
def predict_link_quality(hmm_model, observation_seq):
    state_seq = hmm_model.predict(observation_seq)
    last_state = state_seq[-1]
    predicted_state = np.argmax(hmm_model.transmat_[last_state])
    return predicted_state

# Simulate packet transmission and dynamically calculate metrics (delay, throughput)
def simulate_packet_transmission(G, path):
    if not path:
        return 0, float('inf'), float('inf')
    
    packets_sent = 100
    packets_received = packets_sent
    total_delay = 0
    total_throughput = 0
    
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        
        # Retrieve link properties (these are not stored, so calculate them dynamically)
        signal_strength = random.uniform(-150, 50)  # Simulate signal strength dynamically
        delay = random.randint(10, 100)  # Simulate delay dynamically
        
        # Calculate throughput based on signal strength and delay (simplified model)
        # For instance, throughput could be inversely proportional to delay and directly proportional to signal strength
        throughput = max(0, (signal_strength / delay) * 100)  # Higher signal strength, lower delay means better throughput
        
        total_delay += delay
        total_throughput += throughput
        
        # Simulate packet loss (dynamic network behavior)
        if random.random() > 0.95:  # Simulate packet loss
            packets_received -= 1
    
    # Compute actual throughput as the rate of successful packets
    actual_throughput = (packets_received / packets_sent) * total_throughput
    return actual_throughput, total_delay, len(path) - 1

# Cache routes based on source-destination pairs with dynamic metrics
route_cache = {}

def get_best_route_from_cache(src, dst, G, hmm_model):
    if (src, dst) in route_cache:
        return route_cache[(src, dst)]
    
    # If not cached, predict all possible routes
    all_paths = list(nx.all_simple_paths(G, src, dst, cutoff=3))
    best_path = None
    best_score = float('-inf')
    best_throughput = 0
    best_delay = float('inf')
    # print("HMM")
    for path in all_paths:
        # Predict route quality for each path using HMM
        past_observations = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            # Simulate signal strength, delay, and throughput (dynamic values)
            s = random.uniform(20, 100)
            d = random.randint(10, 100)
            t = (s / d) * 100  # Simplified throughput calculation
            
            past_observations.append([s, d, t])
        
        # Only use HMM prediction if there are observations
        if past_observations:
            # Use HMM to predict the quality of the link based on past observations
            predicted_state = predict_link_quality(hmm_model, np.array(past_observations))
        else:
            predicted_state = 0  # Default to 'good' if no observations
        
        # Select the best path based on predicted state and calculated metrics
        score_map = {0: 3, 1: 2, 2: -1}
        predicted_score = score_map[predicted_state]
        
        total_throughput, total_delay, hops = simulate_packet_transmission(G, path)
        # print(path,total_throughput)
        
        if predicted_score > best_score or (predicted_score == best_score and total_throughput > best_throughput and total_delay < best_delay):
            best_score = predicted_score
            best_path = path
            best_throughput = total_throughput
            best_delay = total_delay
    # print(best_path,best_throughput)
    # Cache the best route for future use
    route_cache[(src, dst)] = (best_path, best_throughput, best_delay)
    return best_path, best_throughput, best_delay


def run_simulation(num_simulations, num_nodes):
    hmm_metrics = {'throughput': [], 'delay': [], 'hops': []}
    aodv_metrics = {'throughput': [], 'delay': [], 'hops': []}
    
    for _ in range(num_simulations):
        G = initialize_graph(num_nodes)
        hmm_model = initialize_hmm()
        src, dst = 0, random.randint(0,num_nodes-1)
        
        # Use cached route selection for HMM
        _, hmm_throughput, hmm_delay = get_best_route_from_cache(src, dst, G, hmm_model)
        # print("HMM",_,hmm_throughput)
        # For AODV, calculate using the shortest path based on delay
        try:
            shortest_path = nx.shortest_path(G, source=src, target=dst, weight='delay')
            aodv_throughput, aodv_delay, aodv_hops = simulate_packet_transmission(G, shortest_path)
            # print("AODV:",shortest_path,aodv_throughput)
        except nx.NetworkXNoPath:
            aodv_throughput, aodv_delay, aodv_hops = 0, float('inf'), float('inf')
        
        hmm_metrics['throughput'].append(hmm_throughput)
        hmm_metrics['delay'].append(hmm_delay)
        hmm_metrics['hops'].append(len(shortest_path) - 1 if shortest_path else 0)
        
        aodv_metrics['throughput'].append(aodv_throughput)
        aodv_metrics['delay'].append(aodv_delay)
        aodv_metrics['hops'].append(aodv_hops)
    
    return hmm_metrics, aodv_metrics

def plot_metrics(hmm_metrics, aodv_metrics):
    metrics = ['throughput', 'delay', 'hops']
    for metric in metrics:
        plt.figure(figsize=(15, 5))
        plt.plot(hmm_metrics[metric], label='HMM')
        plt.plot(aodv_metrics[metric], label='AODV')
        plt.xlabel("Simulation Runs")
        plt.ylabel(metric.capitalize())
        plt.title(f"{metric.capitalize()} Comparison (Line Plot)")
        plt.legend()
        plt.show()

# Run the simulation
num_simulations = 100
num_nodes = 50
hmm_metrics, aodv_metrics = run_simulation(num_simulations, num_nodes)
plot_metrics(hmm_metrics, aodv_metrics)
