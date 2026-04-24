import networkx as nx
import random
import time
import matplotlib.pyplot as plt
from ipv4_config import IPv4Config
from matplotlib.animation import FuncAnimation
import numpy as np
import simpy
from FSPL import get_signal_strength
import csv

PACKET_SIZE = 1024

class Packet:
    def __init__(self, src, dst, created_time):
        self.src = src
        self.dst = dst
        self.created_time = created_time
        # self.buffer_enter_time= 0
        self.hops = 0
        self.path = None

class NetworkSimulator:
    def __init__(self, num_nodes, area_size=(10, 10)):
        self.env = simpy.Environment()
        self.network = nx.Graph()
        self.area_size = area_size
        self.ip_config = IPv4Config(num_nodes)
        
        self.create_nodes(num_nodes)
        self.create_links()
        self.packet_stats = []

    def create_nodes(self, num_nodes):
        width, height = self.area_size
        for i, ip in enumerate(self.ip_config.assign_ips()):
            self.network.add_node(
                i,
                queue=simpy.Store(self.env),
                energy=random.uniform(1, 100),
                pos=(random.uniform(0, width), random.uniform(0, height)),
                ip=ip,
                tx_power=5,
            )

    def create_links(self):
        for i in self.network.nodes:
            for j in self.network.nodes:
                if i != j:
                    pos_i = self.network.nodes[i]['pos']
                    pos_j = self.network.nodes[j]['pos']
                    distance = ((pos_i[0] - pos_j[0]) ** 2 + (pos_i[1] - pos_j[1]) ** 2) ** 0.5
                    
                    signal_i_to_j = get_signal_strength(self.network.nodes[i]['tx_power'], distance)
                    signal_j_to_i = get_signal_strength(self.network.nodes[j]['tx_power'], distance)

                    if signal_i_to_j >= 50.96637507904752 and signal_j_to_i >= 50.96637507904752:
                        bandwidth = 1e7
                        packet_bits = PACKET_SIZE * 8
                        propagation_delay = distance / (2 * 10**8)
                        transmission_delay = packet_bits / bandwidth
                        
                        delay = propagation_delay + transmission_delay
                        throughput = (packet_bits / delay )/1000

                        self.network.add_edge(i, j, delay=delay, throughput=throughput,bandwidth=bandwidth,
                                            distance=distance,signal_i=signal_i_to_j,signal_j=signal_j_to_i)
    
            
    def packet_generator(self, src, dst, interval=1):
        while True:
            yield self.env.timeout(interval)
            packet = Packet(src, dst, self.env.now)
            print(f"[{self.env.now:.3f}] Packet created at src node {src} for dst node {dst}")
            packet.buffer_enter_time = self.env.now
            yield self.network.nodes[src]['queue'].put(packet)
    
    def is_path_valid(self, path):
        return all(self.network.has_edge(path[i], path[i+1]) for i in range(len(path)-1))

    def node_process(self, node_id):
        node = self.network.nodes[node_id]
        queue = node['queue']
        
        while True:
            
            packet = yield queue.get()
            if node_id != packet.src and node_id != packet.dst:
                buffering_exit = self.env.now
                buffering_delay = buffering_exit - packet.buffer_enter_time
            else:
                buffering_delay = 0

            
            if node_id == packet.dst:
                delay = self.env.now - packet.created_time
                print(f"[{self.env.now:.3f}] Packet reached destination {node_id} with delay {delay:.3f} seconds")
                self.packet_stats.append({
                    'src': packet.src,
                    'dst': packet.dst,
                    'created': packet.created_time,
                    'delivered': self.env.now,
                    'hops': packet.hops
                })
            else:
                try:
                    # self.env.process(self.move_nodes())
                    routing_delay=None
                    if packet.path is None or routing_delay is None:
                        start = time.time()
                        packet.path = self.protocol.find_route(self.network, packet.src, packet.dst)
                        end = time.time()
                        path = packet.path
                        routing_delay = end - start
                        packet.routing_delay = routing_delay

                    if node_id not in path or path.index(node_id) + 1 >= len(path):
                        raise IndexError
                    
                    next_hop = path[path.index(node_id) + 1]
                    link = self.network[node_id][next_hop]
                    packet.hops += 1

                    if node_id == packet.src:
                        total_link_delay = link['delay'] + buffering_delay + packet.routing_delay
                    else:
                        total_link_delay = link['delay'] + buffering_delay
                    # print(f"[{self.env.now:.3f}] Node {node_id} dequeued packet. Buffering delay: {buffering_delay:.6f}")
                    link['delay']  = total_link_delay
                    throughput = (1024*8 / link['delay'])/1000
                    link['throughput'] = throughput
                    yield self.env.timeout(total_link_delay)
                    print(f"[{self.env.now:.3f}] Packet forwarded from {node_id} to {next_hop} of path {path}")
                    # self.animate_routing(path,self.protocol)
                    packet.buffer_enter_time = self.env.now
                    yield self.network.nodes[next_hop]['queue'].put(packet)
                    
                except (nx.NetworkXNoPath, IndexError, TypeError):
                    print(f"[{self.env.now:.3f}] No path from {node_id} to {packet.dst}")
    def move_nodes(self):
        while True:
            for node in self.network.nodes:
                x, y = self.network.nodes[node]['pos']
                dx = random.uniform(-10, 10)
                dy = random.uniform(-10, 10)
                self.network.nodes[node]['pos'] = (x + dx, y + dy)
            yield self.env.timeout(1)

    def run_simulation(self, duration=20, packet_interval=1,protocol=None):
         # Reset simulation state
        self.env = simpy.Environment()
        self.packet_stats = []
            
        # Reset queues
        for node_id in self.network.nodes:
            self.network.nodes[node_id]['queue'] = simpy.Store(self.env)
            
        self.protocol=protocol
        print(self.protocol.__name__)

        for node_id in self.network.nodes:
            self.env.process(self.node_process(node_id))

        nodes = list(self.network.nodes)
        flow_pairs = [random.sample(nodes,2) for _ in range(10)]
        for src, dst in flow_pairs:
            self.env.process(self.packet_generator(src, dst, interval=packet_interval))
        
        self.env.run(until=duration)
        total_packets = int(duration / packet_interval) * len(flow_pairs)
        successful = len(self.packet_stats)
        total_delay = sum(p['delivered'] - p['created'] for p in self.packet_stats)
        total_hops = sum(p['hops'] for p in self.packet_stats)
        # print(self.packet_stats)
        # print(total_packets)
        avg_delay = total_delay / successful if successful else 0
        pdr = successful / total_packets if total_packets else 0
        avg_throughput = ((pdr * PACKET_SIZE * 8) / avg_delay)/1000 if avg_delay else 0
        avg_hops = total_hops / successful if successful else 0

        return avg_delay, pdr, avg_throughput, avg_hops

    def animate_routing(self, path, protocol):
        fig, ax = plt.subplots(figsize=(8, 6))
        pos = nx.get_node_attributes(self.network, 'pos')
        src = path[0]
        dst = path[-1]
        # Generate node colors based on src/dst
        node_colors = []
        for node in self.network.nodes:
            if node == src:
                node_colors.append('red')
            elif node == dst:
                node_colors.append('green')
            elif node in path:
                node_colors.append('lightblue')
            else:
                node_colors.append('gray')
        
        nx.draw_networkx_nodes(self.network, pos, node_color=node_colors, node_size=500, ax=ax)
        nx.draw_networkx_labels(self.network, pos, ax=ax)
        
        for node in path:
            x, y = pos[node]
            for r, alpha in zip([0.1, 0.2, 0.3], [0.3, 0.2, 0.1]):
                circle = plt.Circle((x, y), r, color='cyan', alpha=alpha, zorder=0)
                ax.add_patch(circle)

        path_edges = list(zip(path, path[1:]))
        path_line, = ax.plot([], [], 'bo-', lw=2)

        def update(frame):
            if frame < len(path) - 1:
                u, v = path_edges[frame]
                
                nx.draw_networkx_edges(self.network, pos, edgelist=[(u, v)], edge_color='blue', width=2, ax=ax)
                path_line.set_data([pos[path[i]][0] for i in range(frame + 2)], [pos[path[i]][1] for i in range(frame + 2)])
            return path_line,

        ani = FuncAnimation(fig, update, frames=len(path), blit=True, repeat=False, interval=500)
        ax.set_aspect('equal')
        plt.axis('off')
        plt.plot()
        plt.pause(len(path)-1)
        plt.close()


    def collect_performance_data(self, protocol, num_nodes_list):
        d_dict={}
        t_dict={}
        p_dict={}
        h_dict={}
        for p in protocol:
            d_dict[p.__name__] = []
            p_dict[p.__name__] = []
            t_dict[p.__name__] = []
            h_dict[p.__name__] = []
            
        for num_nodes in num_nodes_list:
            simulator = NetworkSimulator(num_nodes, area_size=(100,100))
            curr=20
            for p in protocol:
                # d_dict[p.__name__+f"_{num_nodes}"] = []
                avg_delay, avg_pdr, throughput, avg_hops = simulator.run_simulation(duration=20, packet_interval=1,protocol=p)
                d_dict[p.__name__].append(avg_delay)
                t_dict[p.__name__].append(throughput)
                p_dict[p.__name__].append(avg_pdr)
                h_dict[p.__name__].append(avg_hops)
                curr+=20

        return d_dict, p_dict, t_dict, h_dict

    def plot_performance_graphs(self, protocols, num_nodes_list):
        """Generate delay and packet delivery ratio graphs for different routing protocols."""
        plt.figure(figsize=(12, 5))

        p_dict={}
        t_dict = {}
       
        h_dict={}
        d_dict, p_dict,t_dict,h_dict = self.collect_performance_data(protocols, num_nodes_list)
        
        # print("D_dict",d_dict)
        # print("t_dict",t_dict)
        # print("p_dict",p_dict)
        # print("h_dict",h_dict)
        num_nodes=np.array(num_nodes_list)
        width=-1
        for t in t_dict:
            plt.bar(num_nodes+width, np.array(t_dict[t])/num_nodes,width=2, label=t)
            width+=2
        plt.xlabel("Node number")
        plt.ylabel("Average Throughput (kbps)")
        plt.legend()
        plt.title("Average Throughput vs Node Number")
        plt.show()

        for t in t_dict:
            plt.plot(num_nodes, t_dict[t], marker='o', label=t)
        plt.xlabel("Node number")
        plt.ylabel("Throughput (kbps)")
        plt.legend()
        plt.title("Throughput vs Node Number")
        plt.show()
        width=-1
        for d in d_dict:
            plt.bar(num_nodes+width, np.array(d_dict[d])/num_nodes,width=2, label=d)
            width+=2
        plt.xlabel("Node number")
        plt.ylabel("Average Delay (s)")
        plt.legend()
        plt.title("Average Delay vs Node Number")
        plt.show()

        for d in d_dict:
            plt.plot(num_nodes, d_dict[d], marker='o', label=d)

        plt.xlabel("Node number")
        plt.ylabel("Delays (s)")
        plt.legend()
        plt.title("Delay vs Node Number")
        plt.show()
        width=-1
        for p in p_dict:
            plt.bar(num_nodes+width, np.array(p_dict[p]),width=2, label=p)
            width+=2
        plt.xlabel("Node number")
        plt.ylabel("Average pdr")
        plt.legend()
        plt.title("Average pdr vs Node Number")
        plt.show()

        for p in p_dict:
            plt.plot(num_nodes, p_dict[p], marker='o', label=p)

        plt.xlabel("Node number")
        plt.ylabel("Packet Delivery Ratio")
        plt.legend()
        plt.title("PDR vs Node Number")
        plt.show()
        width=-1
        for h in h_dict:
            plt.bar(num_nodes+width, np.array(h_dict[h]),width=2, label=h)
            width+=2
        plt.xlabel("Node number")
        plt.ylabel("Average Hops")
        plt.legend()
        plt.title("Average Hops vs Node Number")
        plt.show()

        for h in h_dict:
            plt.plot(num_nodes, h_dict[h], marker='o', label=h)

        plt.xlabel("Node number")
        plt.ylabel("Hops")
        plt.legend()
        plt.title("Hops vs Node Number")
        plt.show()