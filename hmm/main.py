
from hmm_protocol import HMMRoutingSimulator
from network2 import NetworkSimulator
from aodv import AODV


num_nodes = 50

sim = NetworkSimulator(num_nodes=num_nodes, area_size=(100, 100))

protocol1 = HMMRoutingSimulator(sim.network)
protocol2 = AODV(sim.network)

protocols = [protocol1,protocol2]

num_nodes_list = [_ for _ in range(5,101,5)]

sim.plot_performance_graphs(protocols, num_nodes_list)
