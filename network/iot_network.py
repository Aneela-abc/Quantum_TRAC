
import numpy as np
import networkx as nx

def build_iot_network(n_nodes=500, seed=23):
    rng=np.random.default_rng(seed)
    pos={i:rng.random(2) for i in range(n_nodes)}
    G=nx.random_geometric_graph(n_nodes, radius=0.095, pos=pos)
    # Connect components using a Euclidean minimum spanning tree over component representatives.
    while not nx.is_connected(G):
        comps=list(nx.connected_components(G))
        best=None
        for ci in range(len(comps)):
            for cj in range(ci+1,len(comps)):
                a=np.array(list(comps[ci]),dtype=int)
                b=np.array(list(comps[cj]),dtype=int)
                pa=np.array([pos[i] for i in a]); pb=np.array([pos[i] for i in b])
                d=((pa[:,None,:]-pb[None,:,:])**2).sum(axis=2)
                ii,jj=np.unravel_index(np.argmin(d),d.shape)
                candidate=(float(d[ii,jj]),int(a[ii]),int(b[jj]))
                if best is None or candidate<best: best=candidate
        _,u,v=best
        G.add_edge(u,v)
    for u,v in G.edges:
        dist=float(np.linalg.norm(np.array(pos[u])-np.array(pos[v])))
        G[u][v]["distance"]=dist
        G[u][v]["energy_cost"]=0.15+dist*0.85
        G[u][v]["delay"]=1.0+dist*8.0
    return G,pos

def node_features(G, seed=23):
    rng=np.random.default_rng(seed)
    f={}
    for n in G.nodes:
        energy=float(rng.uniform(.35,1.0))
        reliability=float(rng.uniform(.35,1.0))
        stability=float(rng.uniform(.35,1.0))
        history=float(rng.uniform(.35,1.0))
        f[n]=[energy,reliability,stability,history]
    return f

def candidate_routes(G, source=0, target=None, k=8):
    """Generate diverse deterministic paths using perturbed edge weights."""
    target=max(G.nodes) if target is None else target
    rng=np.random.default_rng(101)
    paths=[]
    for trial in range(k*3):
        scale=float(rng.uniform(0.0,0.8))
        for u,v,d in G.edges(data=True):
            d["candidate_weight"]=d["distance"]*(1.0+scale*float(rng.random()))
        try:
            path=nx.shortest_path(G,source,target,weight="candidate_weight")
            if path not in paths: paths.append(path)
            if len(paths)>=k: break
        except nx.NetworkXNoPath:
            continue
    if not paths:
        paths=[nx.shortest_path(G,source,target)]
    return paths
