import networkx as nx
import numpy as np
from hmmlearn import hmm
import csv


class HMMRoutingSimulator:
    __name__ = "HMM"


    def __init__(self, network):
        # print("Initialing Graph")
        self.network = network
        self.route_cache = {}
        self.hmm_model = self.initialize_hmm()

    def generate_synthetic_data(self, n_samples):
        distance = np.random.uniform(400, 600, size=n_samples)
        signal_strength_u = np.random.uniform(-80, 50, size=n_samples)
        signal_strength_v = np.random.uniform(-80, 50, size=n_samples)
        energy_u = np.random.uniform(1, 100, size=n_samples)
        energy_v = np.random.uniform(1, 100, size=n_samples)
        bandwidth=np.random.uniform(1e7, 1e7, size=n_samples)
        delay = np.random.uniform(0.001, 0.1, size=n_samples)
        throughput = (100 * 1024 / delay) / 1000
        data = np.column_stack([distance,delay,throughput,signal_strength_u,signal_strength_v,energy_u,energy_v,bandwidth])
        # print(data)
        states = np.zeros(n_samples)
        states[distance >= 500] = 2
        states[delay > 0.010] = 2
        states[throughput < 500] = 2
        states[(delay <= 0.010) & (throughput >= 500) & (distance < 500)] = 0
        states[(delay <= 0.010) & (throughput < 500) & (energy_u > 20) & (energy_v > 20)] = 1

        return data, states

    def initialize_hmm(self):
        X, _ = self.generate_synthetic_data(10000)
        hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=1000)
        hmm_model.fit(X)
        return hmm_model

    def predict_link_quality(self, observation_seq):
        return self.hmm_model.predict(observation_seq)

    def is_path_valid(self, network, path):
        return path and all(network.has_edge(path[i], path[i + 1]) for i in range(len(path) - 1))
    
    def find_route(self, network, src, dst):
        self.network = network
        if (src, dst) in self.route_cache:
            path = self.route_cache[(src, dst)]
            if self.is_path_valid(self.network, path):
                print("using cache")
                return path
            else:
                print(f"[Warning] Invalid cached path {path} – recalculating...")
                del self.route_cache[(src, dst)]

        all_paths = list(nx.all_simple_paths(self.network, src, dst, cutoff=3))
        best_path = None
        best_score = float('-inf')
        best_throughput = 0
        best_delay = 0

        for path in all_paths:
            past_observations = []
            total_throughput = 0
            total_delay = 0
            skip_path = False

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                # print(self.network)

                if self.network.has_edge(u,v):
                    edge_data = self.network[u][v]
                    signal_strength_u = edge_data['signal_i']
                    signal_strength_v = edge_data['signal_j']
                    energy_u = self.network.nodes[u]['energy']
                    energy_v = self.network.nodes[v]['energy']
                    throughput = edge_data['throughput']
                    delay = edge_data['delay']
                    distance = edge_data['distance']
                    bandwidth = edge_data['bandwidth']

                else:
                    # print(f"[Warning] Missing metrics on edge ({u}, {v}) – skipping this path.")
                    skip_path = True
                    break


                total_throughput += throughput
                total_delay += delay
                past_observations.append([distance,delay,throughput,signal_strength_u,signal_strength_v,energy_u,energy_v,bandwidth])

            if skip_path or not past_observations:
                continue

            # print("predicting_state")
            predicted_state = self.predict_link_quality(np.array(past_observations))

            score_map = {0: 3, 1: 2, 2: -1}
            predicted_score = sum(score_map.get(s, 0) for s in predicted_state)

            # print(path, predicted_state, "predicted_score : ", predicted_score)

            if (predicted_score > best_score) or (predicted_score == best_score and total_throughput > best_throughput and total_delay < best_delay):
                best_score = predicted_score
                best_throughput = total_throughput
                best_path = path
                # print(best_path)
                best_delay = total_delay

        self.route_cache[(src, dst)] = best_path
        return best_path
