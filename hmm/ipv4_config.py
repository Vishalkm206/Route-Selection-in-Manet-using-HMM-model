import ipaddress

class IPv4Config:
    def __init__(self, num_nodes):
        self.base_ip = ipaddress.IPv4Network("192.168.1.0/24")
        self.ip_list = [str(ip) for ip in self.base_ip.hosts()][:num_nodes]
        self.ip_to_node = {self.ip_list[i]: i for i in range(len(self.ip_list))}

    def assign_ips(self):
        return self.ip_list

    def get_node_by_ip(self, ip):
        return self.ip_to_node.get(ip, None)
