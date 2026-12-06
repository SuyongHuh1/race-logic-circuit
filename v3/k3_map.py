"""K3 (c) mapping analysis: cross-board edges/wires for MNIST class nets split over k boards. No learning."""
import sys, json, numpy as np, networkx as nx
sys.path.insert(0, '.')
from golden import GoldenNet
from networkx.algorithms.community import kernighan_lin_bisection
def make(L, seed):
    net = GoldenNet(196, 8, L, fan_in=6, seed=seed, skip=False, disjoint_out='all', out_fan_in=12, out_theta=3)
    return net
def stats(net, part, k):
    ns = net.n_src; E = 0; W = set(); tot = 0
    for c, s in enumerate(net.src):
        for u in s:
            if u < ns: continue
            tot += 1
            if part[u - ns] != part[c]: E += 1; W.add((u - ns, part[c]))
    return E, len(W), tot
def layer_of(net):
    lay = np.zeros(net.n_cells, int)
    for li, nodes in enumerate(net.layer_nodes):
        for nd in nodes: lay[nd - net.n_src] = li
    lay[[o - net.n_src for o in net.out_nodes]] = len(net.layer_nodes)
    return lay
def mincut(net, k, seed):
    G = nx.Graph(); G.add_nodes_from(range(net.n_cells)); ns = net.n_src
    for c, s in enumerate(net.src):
        for u in s:
            if u >= ns:
                a, b = u - ns, c
                G.add_edge(a, b, weight=G[a][b]['weight'] + 1 if G.has_edge(a, b) else 1)
    parts = [set(range(net.n_cells))]
    while len(parts) < k:
        parts.sort(key=len); big = parts.pop()
        A, B = kernighan_lin_bisection(G.subgraph(big), weight='weight', seed=seed); parts += [set(A), set(B)]
    part = np.zeros(net.n_cells, int)
    for i, p in enumerate(parts):
        for v in p: part[v] = i
    return part
out = []
for L in ([80, 60], [320, 240]):
    for seed in (101, 102, 103):
        net = make(L, seed); lay = layer_of(net); rng = np.random.default_rng(seed)
        for k in (2, 4, 8):
            rnd = np.array_split(rng.permutation(net.n_cells), k); pr = np.zeros(net.n_cells, int)
            for i, g in enumerate(rnd): pr[g] = i
            for name, part in (('random', pr), ('mincut', mincut(net, k, seed))):
                E, W, tot = stats(net, part, k); out.append(dict(L=L, seed=seed, k=k, method=name, cut_edges=E, wires=W, cell_edges=tot))
        # layer cuts: k=2 (L1 | L2+out), k=3 (L1 | L2 | out)
        for k, part in ((2, np.minimum(lay, 1)), (3, lay)):
            E, W, tot = stats(net, part, k); out.append(dict(L=L, seed=seed, k=k, method='layer', cut_edges=E, wires=W, cell_edges=tot))
json.dump(out, open('./v3/k3_map.json', 'w'))
import collections
A = collections.defaultdict(list)
for r in out: A[(tuple(r['L']), r['k'], r['method'])].append((r['cut_edges'], r['wires'], r['cell_edges']))
for key, v in sorted(A.items()):
    v = np.array(v); print(key, 'cut edges %.0f / %d (%.0f%%)' % (v[:, 0].mean(), v[0, 2], 100 * v[:, 0].mean() / v[0, 2]), 'wires %.0f' % v[:, 1].mean())
