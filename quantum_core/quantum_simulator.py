
"""Small, transparent state-vector quantum simulator for the Q-TRAC prototype.
This is a simulator implementation (not a claim of execution on quantum hardware).
"""
import numpy as np

def ry(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    return np.array([[c, -s], [s, c]], dtype=complex)

def rz(theta):
    return np.array([[np.exp(-1j*theta/2), 0], [0, np.exp(1j*theta/2)]], dtype=complex)

def apply_single(state, gate, qubit, n):
    tensor=state.reshape([2]*n)
    tensor=np.moveaxis(tensor, qubit, 0)
    tensor=np.tensordot(gate, tensor, axes=([1],[0]))
    tensor=np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)

def apply_cnot(state, control, target, n):
    out=state.copy()
    for idx in range(2**n):
        if (idx >> (n-1-control)) & 1:
            flipped=idx ^ (1 << (n-1-target))
            if idx < flipped:
                out[idx],out[flipped]=state[flipped],state[idx]
    return out

def probabilities(state):
    p=np.abs(state)**2
    return p/p.sum()

def measure(state, shots=2048, rng=None):
    rng=np.random.default_rng() if rng is None else rng
    p=probabilities(state)
    counts=rng.multinomial(shots,p)
    return counts/shots, counts

def z_expectation(state, qubit, n):
    p=probabilities(state)
    return float(sum((1 if ((i >> (n-1-qubit))&1)==0 else -1)*p[i] for i in range(2**n)))

def encode_features(features, entangle=True):
    """Encode [energy, reliability, stability, history] in a 4-qubit variational state."""
    x=np.clip(np.asarray(features,dtype=float),0,1)
    n=4
    s=np.zeros(2**n,dtype=complex); s[0]=1
    for q,v in enumerate(x):
        s=apply_single(s,ry(np.pi*v),q,n)
        s=apply_single(s,rz(np.pi*(v-0.5)),q,n)
    if entangle:
        for q in range(n-1):
            s=apply_cnot(s,q,q+1,n)
        s=apply_cnot(s,3,0,n)
    return s

def quantum_trust(features):
    """Trust proxy from measured Z expectations; maps to [0,1]."""
    s=encode_features(features)
    z=np.array([z_expectation(s,q,4) for q in range(4)])
    return float(np.clip(0.5+0.5*np.mean(z),0,1)),s

def state_fidelity(a,b):
    return float(np.abs(np.vdot(a,b))**2)

def reduced_density(state, keep, n):
    """Partial trace for pure state; keep is list of qubit indices."""
    tensor=state.reshape([2]*n)
    traced=[q for q in range(n) if q not in keep]
    perm=keep+traced
    t=np.transpose(tensor,perm).reshape(2**len(keep),-1)
    return t @ t.conj().T

def entanglement_entropy(state, keep=(0,1), n=4):
    rho=reduced_density(state,list(keep),n)
    vals=np.linalg.eigvalsh(rho).real
    vals=vals[vals>1e-12]
    return float(-np.sum(vals*np.log2(vals)))

def depolarizing_like_noise(state, strength, rng=None):
    """Reproducible simple stochastic Pauli-X/Z channel applied to each qubit."""
    rng=np.random.default_rng() if rng is None else rng
    s=state.copy(); n=int(np.log2(len(s)))
    for q in range(n):
        if rng.random()<strength/2:
            x=np.zeros_like(s)
            for i in range(2**n):
                j=i ^ (1 << (n-1-q)); x[j]=s[i]
            s=x
        if rng.random()<strength/2:
            for i in range(2**n):
                if (i >> (n-1-q))&1: s[i]*=-1
    return s/np.linalg.norm(s)

def apply_rx(state, beta, qubit, n):
    out=state.copy()
    stride=1 << (n-1-qubit)
    block=2*stride
    c=np.cos(beta); s=-1j*np.sin(beta)
    for start in range(0, len(state), block):
        a=state[start:start+stride].copy()
        b=state[start+stride:start+block].copy()
        out[start:start+stride]=c*a+s*b
        out[start+stride:start+block]=s*a+c*b
    return out

def qaoa_state(costs, gamma, beta, p_layers=1):
    """QAOA-style diagonal cost phase + X mixer for one-hot route candidates.
    Basis state i encodes candidate route i; costs are normalized to [0,1].
    """
    costs=np.asarray(costs,dtype=float)
    n=int(np.ceil(np.log2(len(costs))))
    dim=2**n
    padded=np.ones(dim)*1.2
    padded[:len(costs)]=costs
    s=np.ones(dim,dtype=complex)/np.sqrt(dim)
    for layer in range(p_layers):
        g=gamma[layer] if hasattr(gamma,'__len__') else gamma
        b=beta[layer] if hasattr(beta,'__len__') else beta
        s *= np.exp(-1j*g*padded)
        for q in range(n):
            s=apply_rx(s,b,q,n)
    return s

def optimize_qaoa(costs, seed=7, trials=180, p_layers=1):
    rng=np.random.default_rng(seed)
    best=None
    for _ in range(trials):
        gamma=rng.uniform(0,np.pi,p_layers)
        beta=rng.uniform(0,np.pi/2,p_layers)
        s=qaoa_state(costs,gamma,beta,p_layers)
        p=probabilities(s)
        expected=float(np.dot(p[:len(costs)],np.asarray(costs))+p[len(costs):].sum()*1.2)
        if best is None or expected<best[0]:
            best=(expected,gamma,beta,s)
    return best

def quantum_amplitude_aco(costs, trust, iterations=25, ants=96, seed=7):
    """Quantum-amplitude pheromone model: RY-prepared amplitude state is sampled;
    route quality/trust updates the rotation angles each iteration.
    """
    rng=np.random.default_rng(seed)
    costs=np.asarray(costs,dtype=float)
    trust=np.asarray(trust,dtype=float)
    norm=(costs-costs.min())/(np.ptp(costs)+1e-9)
    quality=np.clip(0.65*(1-norm)+0.35*trust,0,1)
    theta=np.ones(len(costs))*0.7
    history=[]
    for _ in range(iterations):
        amps=np.sin(theta/2)
        probs=amps**2
        probs=probs/(probs.sum()+1e-12)
        chosen=rng.choice(len(costs),size=ants,p=probs)
        best=int(chosen[np.argmin(costs[chosen]+(1-trust[chosen])*0.35)])
        history.append(float(costs[best]))
        target=np.clip(quality,0,1)
        theta=np.clip(theta+0.18*(target-theta/np.pi),0.05,np.pi-0.05)
        theta[best]=min(np.pi-0.02,theta[best]+0.12)
    amps=np.sin(theta/2); probs=amps**2; probs/=probs.sum()
    return int(np.argmax(probs)),np.asarray(history),probs,theta


def qnn_probability(features, params):
    """Four-qubit variational quantum classifier; output is derived from a Pauli-Z measurement."""
    x=np.clip(np.asarray(features,dtype=float),0,1)
    s=encode_features(x,entangle=True)
    for q in range(4):
        s=apply_single(s,ry(float(params[q])),q,4)
    # Entangling variational layer
    for q in range(3):
        s=apply_cnot(s,q,q+1,4)
    z=z_expectation(s,0,4)
    return float(np.clip((1.0-z)/2.0,1e-7,1-1e-7))

def train_quantum_trust_classifier(X, y, seed=23, maxiter=100):
    """Fit a compact variational circuit using BCE; returns params and held-out probabilities."""
    from scipy.optimize import minimize
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
    rng=np.random.default_rng(seed)
    init=rng.normal(0,0.15,4)
    def loss(params):
        probs=np.array([qnn_probability(x,params) for x in X])
        return float(-np.mean(y*np.log(probs)+(1-y)*np.log(1-probs)))
    opt=minimize(loss,init,method="L-BFGS-B",options={"maxiter":maxiter})
    return opt.x, float(opt.fun), bool(opt.success)
