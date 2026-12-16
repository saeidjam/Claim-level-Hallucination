import networkx as nx


def build_graph(name, n, seed, cfg):
    t = cfg["topology"]
    if name == "isolated":
        g = nx.empty_graph(n)
    elif name == "ring":
        g = nx.cycle_graph(n)
    elif name == "fully_connected":
        g = nx.complete_graph(n)
    elif name == "erdos_renyi":
        s = seed
        while True:
            g = nx.erdos_renyi_graph(n, t["erdos_renyi_p"], seed=s)
            if nx.is_connected(g):
                break
            s += 1000
    elif name == "small_world":
        k = min(t["small_world_k"], n - 1 - (n - 1) % 2) if n > 2 else 2
        g = nx.connected_watts_strogatz_graph(n, max(2, k), t["small_world_p"], seed=seed, tries=1000)
    elif name == "scale_free":
        g = nx.barabasi_albert_graph(n, min(t["scale_free_m"], n - 1), seed=seed)
    else:
        raise ValueError(name)
    d = nx.DiGraph()
    d.add_nodes_from(range(n))
    for u, v in g.edges():
        d.add_edge(u, v)
        d.add_edge(v, u)
    return d


def structural_influence(g):
    pr = nx.pagerank(g)
    m = max(pr.values())
    return {k: v / m for k, v in pr.items()}


def in_neighbors(g, i):
    return sorted(g.predecessors(i))
