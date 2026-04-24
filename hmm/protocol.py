import networkx as nx
import random
import numpy as np
from hmmlearn import hmm

class HMMRoutingSimulator:
    __name__="HMM"
    def __init__(self, network):
        self.network = network
        self.route_cache = {}
        self.hmm_model = self.initialize_hmm()
        self.link_metrics = self.initialize_link_metrics()

    def initialize_link_metrics(self):
        link_metrics = {}
        for u, v in self.network.edges():
            signal_strength = random.uniform(-150, 10)
            power = random.uniform(0, 100)
            delay = random.uniform(0.001, 0.03)
            throughput = (100 *1024 / delay) / 1000
            link_metrics[(u, v)] = (signal_strength,power, delay, throughput)
            link_metrics[(v, u)] = (signal_strength,power, delay, throughput)
        return link_metrics
    
    def generate_synthetic_data(self, n_samples):
        signal_strength = np.random.uniform(-150, 10, size=n_samples)
        power = np.random.uniform(0, 100, size=n_samples)
        delay = np.random.uniform(0.001, 0.1, size=n_samples)
        throughput = (np.random.randint(50,100) *1024 / delay) /1000
        # print(throughput)
        data = np.column_stack([signal_strength,power, delay, throughput])
        states = np.zeros(n_samples)
        states[power <= 5 ] = 2
        states[delay > 0.060] = 2
        states[throughput < 500] = 2
        states[(delay <= 0.060) & (throughput >= 500) & (power >= 10)] = 0
        states[(delay <= 0.060) & (throughput < 500) & (power < 10) & (power > 5)] = 1
        return data, states
    
    def initialize_hmm(self):
        print("initializing HMM model")
        X, _ = self.generate_synthetic_data(10000)
        hmm_model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=1000)
        hmm_model.fit(X)
        return hmm_model
    
    def predict_link_quality(self, observation_seq):
        state_seq = self.hmm_model.predict(observation_seq)
        return state_seq
    
    def find_route(self,network, src, dst):
        if (src, dst) in self.route_cache:
            # print("using cache")
            return self.route_cache[(src, dst)]
        all_paths = list(nx.all_simple_paths(network, src, dst, cutoff=2))
        best_path = None
        best_score = float('-inf')
        best_throughput=0
        best_delay=0
        for path in all_paths:
            past_observations = []
            total_throughput=0
            total_delay=0
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                if (u, v) in self.link_metrics:
                    signal_strength,power_left, delay, throughput = self.link_metrics[(u, v)]
                else:
                    signal_strength = random.uniform(-150, 10)
                    power_left = random.uniform(0,100)
                    delay = random.uniform(0.001, 0.03)
                    throughput = (100 *1024 / delay) /1000
                print(u,"--->",v)
                print("signal_strength:",signal_strength)
                print("powerleft:",power_left)
                print("delay:",delay)
                print("throughput:",throughput)
                total_throughput+=throughput
                total_delay+=delay
                past_observations.append([signal_strength,power_left, delay, throughput])
                
            if past_observations:
                print("predicting_state")
                predicted_state = self.predict_link_quality(np.array(past_observations))
            else:
                predicted_state = 0
            score_map = {0: 3, 1: 2, 2: -1}

            def replace_values_with_score_map(arr, score_map):
                new_arr = arr.copy()
                
                for original_value, replacement_value in score_map.items():
                    new_arr[arr == original_value] = replacement_value
                
                return new_arr
            predicted_score = replace_values_with_score_map(predicted_state, score_map).sum()
            print(path,predicted_state,"predicted_score : ",predicted_score)

            if (predicted_score > best_score) or (predicted_score==best_score and total_throughput > best_throughput and total_delay < best_delay) :
                best_score = predicted_score
                best_throughput = total_throughput
                best_path = path
                best_delay = total_delay
        self.route_cache[(src, dst)] = (best_path)
        return best_path



    