import networkx as nx
import random
import time
import matplotlib.pyplot as plt
from ipv4_config import IPv4Config
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import simpy

PACKET_SIZE = 1024

class Packet:
    def __init__(self, src, dst, created_time):
        self.src = src
        self.dst = dst
        self.created_time = created_time

class NetworkSimulator:
    def __init__(self, num_nodes, area_size=(10, 10)):
        self.env = simpy.Environment()
        self.network = nx.Graph()
        self.area_size = area_size
        self.ip_config = IPv4Config(num_nodes)
        self.create_nodes(num_nodes)
        self.create_links()

    def create_nodes(self, num_nodes):
        width, height = self.area_size
        for i, ip in enumerate(self.ip_config.assign_ips()):
            self.network.add_node(
                i,
                queue=simpy.Store(self.env),
                signal_strength=random.uniform(-150, 50),
                power_left=random.uniform(1, 100),
                processed_packets=0,
                processed_packets_test=0,
                pos=(random.uniform(0, width), random.uniform(0, height)),
                ip=ip
            )

    def create_links(self):
        for i in self.network.nodes:
            for j in self.network.nodes:
                if i != j and random.random() < 0.5:
                    delay = random.uniform(0.01, 0.1)
                    throughput = random.uniform(500, 10000)
                    signal_strength = random.uniform(-150, 50)
                    power = random.uniform(1, 100)
                    self.network.add_edge(i, j, delay=delay, throughput=throughput, signal_strength=signal_strength, power=power)

    def packet_generator(self, src, dst, interval=1):
        while True:
            yield self.env.timeout(interval)
            packet = Packet(src, dst, self.env.now)
            print(f"[{self.env.now:.3f}] Packet created at node source: {src} for destination: {dst}")
            yield self.network.nodes[src]['queue'].put(packet)

    def node_process(self, node_id):
        node = self.network.nodes[node_id]
        queue = node['queue']
        while True:
            packet = yield queue.get()
            if node_id == packet.dst:
                delay = self.env.now - packet.created_time
                print(f"[{self.env.now:.3f}] Packet reached destination {node_id} with delay {delay:.3f} seconds")
                node['processed_packets'] += 1
            else:
                try:
                    path = nx.shortest_path(self.network, source=node_id, target=packet.dst)
                    next_hop = path[path.index(node_id) + 1]
                    link = self.network[node_id][next_hop]
                    yield self.env.timeout(link['delay'])
                    print(f"[{self.env.now:.3f}] Packet forwarded from {node_id} to {next_hop}")
                    yield self.network.nodes[next_hop]['queue'].put(packet)
                except (nx.NetworkXNoPath, IndexError):
                    print(f"[{self.env.now:.3f}] No path from {node_id} to {packet.dst}")

    def run_simulation(self, duration=20, packet_interval=1):
        for node_id in self.network.nodes:
            self.env.process(self.node_process(node_id))

        nodes = list(self.network.nodes)
        flow_pairs = [random.sample(nodes, 2) for _ in range(5)]
        for src, dst in flow_pairs:
            self.env.process(self.packet_generator(src, dst, interval=packet_interval))

        self.env.run(until=duration)

        total_packets = int(duration / packet_interval) * len(flow_pairs)
        successful_packets = sum(self.network.nodes[n]['processed_packets'] for n in self.network.nodes)
        total_delay = successful_packets * packet_interval  # rough estimate
        total_hops = successful_packets  # rough assumption: 1 hop per success

        avg_delay = total_delay / successful_packets if successful_packets else 0
        throughput = ((successful_packets * PACKET_SIZE) / duration) / 1000 if duration else 0
        pdr = successful_packets / total_packets if total_packets else 0
        avg_hops = total_hops // len(flow_pairs) if flow_pairs else 0

        return avg_delay, pdr, throughput, avg_hops


    
    def animate_routing(self, path,protocol):
        fig, ax = plt.subplots(figsize=(8, 6))
        pos = nx.get_node_attributes(self.network, 'pos')
        edge_colors = []
        for u, v in self.network.edges():
           
            signal_strength = random.uniform(-150, 50)
            delay = random.uniform(0.001, 0.100)
            throughput = (signal_strength / delay) * 100
            observation_seq = np.array([[signal_strength, delay, throughput]])

            predicted_state = protocol.predict_link_quality(observation_seq)
            if predicted_state == 0:  # Good link
                edge_colors.append('green')
            else:  # Bad link
                edge_colors.append('red')

        nx.draw(self.network, pos, with_labels=True, node_color='lightblue', edge_color=edge_colors, width=2, node_size=500, ax=ax)
        
        nx.draw(self.network, pos, with_labels=True, node_color='lightblue', edge_color='gray', ax=ax)

        path_edges = list(zip(path, path[1:]))
        path_line, = ax.plot([], [], 'bo-', lw=2)

        def update(frame):
            if frame < len(path) - 1:
                u, v = path_edges[frame]
                nx.draw_networkx_edges(self.network, pos, edgelist=[(u, v)], edge_color='blue', width=2, ax=ax)
                path_line.set_data([pos[path[i]][0] for i in range(frame + 2)], [pos[path[i]][1] for i in range(frame + 2)])
            return path_line,


        ani = FuncAnimation(fig, update, frames=len(path), blit=True, repeat=False, interval=500)

        plt.show() 
        # plt.pause(2)
        # plt.close(fig) 

    def collect_performance_data(self, protocol, num_nodes_list):
        """Simulate and collect delay & packet delivery ratio for different node numbers."""
        delays = []
        pdrs = []
        total_throughput=[]
        hops=[]

        for num_nodes in num_nodes_list:
            # Simulate network with current node count
            self.__init__(num_nodes) 

            total_packets = 100  # Example: 100 packets sent
            successful_packets = 0
            total_delay = 0
            hop=0
            for i in range(total_packets):
                available_ips = list(self.ip_config.ip_to_node.keys())
                src_ip, dest_ip = random.sample(available_ips, 2)
                start_time = time.time()
                path = self.send_packet(src_ip, dest_ip, protocol)
                end_time = time.time()
                hop+=(len(path)-1)
                delay = end_time - start_time
                if path:
                    successful_packets += 1
                    total_delay += delay
            # Calculate metrics
            avg_delay = total_delay / successful_packets if successful_packets else 0
            throughput= ((successful_packets * PACKET_SIZE)/total_delay)/1000  #KBps
            # print(throughput)
            pdr = successful_packets / total_packets
            total_throughput.append(throughput)
            delays.append(avg_delay)
            pdrs.append(pdr)
            hops.append(hop//total_packets)

        return num_nodes_list, delays, pdrs,total_throughput,hops

    def plot_performance_graphs(self, protocols, num_nodes_list):
        """Generate delay and packet delivery ratio graphs for different routing protocols."""
        plt.figure(figsize=(12, 5))

        p_dict={}
        t_dict = {}
        d_dict={}
        h_dict={}
        for protocol in protocols:
            print(protocol.__name__)
            num_nodes, delays, pdrs,tt,hp = self.collect_performance_data(protocol, num_nodes_list)
            p_dict[protocol.__class__.__name__]=pdrs
            t_dict[protocol.__class__.__name__]=tt
            h_dict[protocol.__class__.__name__]=hp
            d_dict[protocol.__class__.__name__]=delays
        num_nodes=np.array(num_nodes)
        width=-1
        for t in t_dict:
            plt.bar(num_nodes+width, np.array(t_dict[t])/num_nodes,width=2, label=t)
            width+=2
        plt.xlabel("Node number")
        plt.ylabel("Average Throughput (KBps)")
        plt.legend()
        plt.title("Average Throughput vs Node Number")
        plt.show()
        # print(h_dict)

        for t in t_dict:
            plt.plot(num_nodes, t_dict[t], marker='o', label=t)
        plt.xlabel("Node number")
        plt.ylabel("Throughput (KBps)")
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
