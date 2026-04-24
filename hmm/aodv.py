import networkx as nx
import random

class AODV:
    __name__="AODV"
    def __init__(self, network):
        self.network = network
        self.routing_table = {}
        self.sequence_number = {}  # Sequence numbers for each node
        self.rreq_id = 0  # RREQ identifier tracking

    def send_rreq(self, src, dst):
        """Broadcast a Route Request (RREQ)"""
        self.rreq_id += 1
        if dst in self.routing_table:
            return self.routing_table[dst]
        
        paths = list(nx.all_simple_paths(self.network, src, dst, cutoff=4))
        if not paths:
            return None
        
        best_path = min(paths, key=lambda path: len(path))
        self.routing_table[dst] = best_path
        return best_path
    
    def send_rrep(self, src, dst):
        """Unicast a Route Reply (RREP) back to the source"""
        if dst in self.routing_table:
            return self.routing_table[dst]
        return None
    
    def send_rerr(self, unreachable_node):
        """Send a Route Error (RERR) message when a route breaks"""
        for dst, path in list(self.routing_table.items()):
            if unreachable_node in path:
                del self.routing_table[dst]
    
    def forward_packet(self, src, dst):
        """Find and return the best route to the destination"""
        if dst in self.routing_table:

            return self.routing_table[dst]
        return self.send_rreq(src, dst)
    
    def find_route(self,network, src, dst):
        """Forward a packet based on the routing table"""
        if len(self.network.nodes)!=len(network.nodes):
            self.routing_table={}
            # return None
        self.network = network
        route = self.forward_packet(src, dst)
        if route:
            return route
        else:
            self.send_rerr(dst)  # Send RERR if no route found
            return None
