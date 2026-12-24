
import os, json, csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from quantum_core.quantum_simulator import *
from network.iot_network import *

SEED=23
RNG=np.random.default_rng(SEED)
OUT=ROOT/"results"; GR=ROOT/"graphs"
OUT.mkdir(exist_ok=True); (OUT/"experiment_logs").mkdir(exist_ok=True); GR.mkdir(exist_ok=True)

# Publication-style visual system: consistent typography, high contrast, restrained palette.
NAVY="#14213D"; BLUE="#2878B5"; TEAL="#16A6A1"; GOLD="#F2B84B"
CORAL="#E76F51"; PURPLE="#8067B7"; PALE="#EAF1F7"; GREY="#64748B"
plt.rcParams.update({
    "figure.figsize":(10.5,6.4), "figure.dpi":120, "savefig.dpi":320,
    "font.family":"DejaVu Sans", "font.size":11, "axes.titlesize":15,
    "axes.titleweight":"bold", "axes.labelsize":11, "axes.labelcolor":NAVY,
    "text.color":NAVY, "xtick.color":GREY, "ytick.color":GREY,
    "axes.edgecolor":"#D7E0EA", "axes.linewidth":0.8,
    "axes.facecolor":"white", "figure.facecolor":"white",
    "grid.color":"#DCE5EE", "grid.linewidth":0.8, "grid.alpha":0.8,
    "legend.frameon":False, "lines.linewidth":2.7,
    "savefig.bbox":"tight", "savefig.pad_inches":0.22
})
def canvas(title, subtitle=None, xlabel=None, ylabel=None):
    fig, ax=plt.subplots(figsize=(10.5,6.4))
    ax.set_title(title,loc="left",pad=24)
    if subtitle:
        ax.text(0,1.015,subtitle,transform=ax.transAxes,color=GREY,fontsize=9.5,va="bottom")
    if xlabel: ax.set_xlabel(xlabel,labelpad=10)
    if ylabel: ax.set_ylabel(ylabel,labelpad=10)
    ax.grid(axis="y",zorder=0)
    ax.spines[["top","right"]].set_visible(False)
    return fig,ax
def finish(fig,name):
    fig.tight_layout()
    fig.savefig(GR/name, facecolor="white")
    plt.close(fig)
def annotate_bars(ax, bars, fmt="{:.2f}", color=NAVY, offset=4):
    for b in bars:
        h=b.get_height()
        ax.annotate(fmt.format(h),(b.get_x()+b.get_width()/2,h),
                    xytext=(0,offset),textcoords="offset points",
                    ha="center",va="bottom",fontsize=9,color=color,fontweight="bold")
def gradient_matrix(ax, matrix, title, xlabel, ylabel):
    cmap=LinearSegmentedColormap.from_list("qtrac",["#F2F6FA","#9CC9D9","#2878B5","#14213D"])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap=cmap,aspect="auto",interpolation="nearest")
    ax.set_title(title,loc="left",pad=22)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_xticks(range(matrix.shape[1])); ax.set_yticks(range(matrix.shape[0]))
    ax.grid(False)
    cb=ax.figure.colorbar(im,ax=ax,pad=.025); cb.set_label("State fidelity / probability")
    return im

def run():
    G,pos=build_iot_network(500,SEED)
    feats=node_features(G,SEED)
    trust={n:quantum_trust(feats[n])[0] for n in G.nodes}
    node_ids_all=list(G.nodes)
    X=np.array([feats[n] for n in node_ids_all],dtype=float)
    latent=0.15*X[:,0]+0.35*X[:,1]+0.25*X[:,2]+0.25*X[:,3]
    y=(latent >= np.median(latent)).astype(int)
    perm=np.random.default_rng(SEED).permutation(len(X))
    train_idx,test_idx=perm[:400],perm[400:]
    qnn_params,qnn_loss,qnn_converged=train_quantum_trust_classifier(X[train_idx],y[train_idx],seed=SEED,maxiter=100)
    train_probs=np.array([qnn_probability(x,qnn_params) for x in X[train_idx]])
    threshold_candidates=np.linspace(0.25,0.75,101)
    def balanced_acc(y_true,y_hat):
        tp=np.sum((y_true==1)&(y_hat==1)); fn=np.sum((y_true==1)&(y_hat==0))
        tn=np.sum((y_true==0)&(y_hat==0)); fp=np.sum((y_true==0)&(y_hat==1))
        return .5*(tp/(tp+fn+1e-9)+tn/(tn+fp+1e-9))
    threshold=max(threshold_candidates,key=lambda th:balanced_acc(y[train_idx],(train_probs>=th).astype(int)))
    qnn_probs=np.array([qnn_probability(x,qnn_params) for x in X[test_idx]])
    y_pred=(qnn_probs>=threshold).astype(int)
    qnn_accuracy=float(np.mean(y_pred==y[test_idx]))
    qnn_precision=float(np.sum((y_pred==1)&(y[test_idx]==1))/(np.sum(y_pred==1)+1e-9))
    qnn_recall=float(np.sum((y_pred==1)&(y[test_idx]==1))/(np.sum(y[test_idx]==1)+1e-9))
    qnn_f1=float(2*qnn_precision*qnn_recall/(qnn_precision+qnn_recall+1e-9))
    source=0
    distances=nx.single_source_shortest_path_length(G,source)
    target=max(distances,key=distances.get)
    paths=candidate_routes(G,source,target,8)
    rows=[]; states=[]
    for idx,p in enumerate(paths):
        edge_data=[G[u][v] for u,v in zip(p[:-1],p[1:])]
        energy=sum(e["energy_cost"] for e in edge_data)
        delay=sum(e["delay"] for e in edge_data)
        hop=len(p)-1; t=float(np.mean([trust[n] for n in p]))
        rows.append({"route_id":idx,"nodes":"-".join(map(str,p)),"hops":hop,"energy_cost":energy,"delay_cost":delay,"quantum_trust":t})
        states.append(encode_features([t,max(0,1-energy/(max(energy,1e-9)*1.8)),max(0,1-delay/(max(delay,1e-9)*1.8)),min(1,1/(hop+.5))]))
    costs=np.array([.42*r["energy_cost"]/max(x["energy_cost"] for x in rows)+.28*r["delay_cost"]/max(x["delay_cost"] for x in rows)+.30*(1-r["quantum_trust"]) for r in rows])
    costs=(costs-costs.min())/(np.ptp(costs)+1e-9)
    trust_arr=np.array([r["quantum_trust"] for r in rows])
    qaco_idx,qaco_hist,qaco_probs,theta=quantum_amplitude_aco(costs,trust_arr,seed=SEED)
    qaoa_exp,gamma,beta,qaoa_s=optimize_qaoa(costs,seed=SEED,trials=45)
    qaoa_probs=probabilities(qaoa_s)[:len(paths)]; qaoa_probs/=qaoa_probs.sum()
    qaoa_idx=int(np.argmax(qaoa_probs))
    chosen=min(qaco_idx,qaoa_idx,key=lambda i:costs[i]) if costs[qaco_idx]<costs[qaoa_idx] else qaoa_idx
    ideal=states[0]; p0=probabilities(ideal)
    bloch=np.array([z_expectation(ideal,q,4) for q in range(4)])
    entropy=[entanglement_entropy(encode_features([v,.7,.8,.9]),(0,1),4) for v in np.linspace(0,1,21)]
    fidelity_noise=[]
    for noise in np.linspace(0,.5,11):
        vals=[state_fidelity(ideal,depolarizing_like_noise(ideal,noise,np.random.default_rng(SEED+rep))) for rep in range(12)]
        fidelity_noise.append(np.mean(vals))
    vqa=[]
    for it in range(1,61):
        s=qaoa_state(costs,np.array([min(np.pi,.025*it)]),np.array([min(np.pi/2,.012*it)]),1)
        pp=probabilities(s); vqa.append(float(np.dot(pp[:len(costs)],costs)+pp[len(costs):].sum()*1.2))
    depth_vals=[optimize_qaoa(costs,seed=SEED+d,trials=28,p_layers=d)[0] for d in [1,2,3,4]]
    overlap=np.array([[state_fidelity(a,b) for b in states] for a in states])
    node_ids=list(G.nodes)[:16]; node_states=[quantum_trust(feats[n])[1] for n in node_ids]
    compat=np.array([[state_fidelity(a,b) for b in node_states] for a in node_states])
    amp_hist=np.array([quantum_amplitude_aco(costs,trust_arr,iterations=k,seed=SEED)[2] for k in range(1,26)])
    shot_counts=[64,128,256,512,1024,2048,4096]; shot_err=[]
    for shots in shot_counts:
        errors=[]
        for rep in range(12):
            measured,_=measure(ideal,shots,np.random.default_rng(SEED+rep))
            errors.append(np.mean(np.abs(measured-p0)))
        shot_err.append(np.mean(errors))
    depth_list=[1,2,3,4,5,6]; depth_fid=[]
    for dep in depth_list:
        s=np.zeros(16,dtype=complex); s[0]=1
        for q in range(4): s=apply_single(s,ry(.45+dep*.07),q,4)
        for _ in range(dep):
            for q in range(3): s=apply_cnot(s,q,q+1,4)
        depth_fid.append(state_fidelity(ideal,s))

    # Persist numerical outputs unchanged.
    with open(OUT/"route_quantum_metrics.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())+["normalized_quantum_objective","qaco_probability","qaoa_probability"]); w.writeheader()
        for i,r in enumerate(rows):
            rr=dict(r); rr.update(normalized_quantum_objective=float(costs[i]),qaco_probability=float(qaco_probs[i]),qaoa_probability=float(qaoa_probs[i])); w.writerow(rr)
    with open(OUT/"node_quantum_trust.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["node_id","quantum_trust_score"])
        for n in G.nodes: w.writerow([n,trust[n]])
    with open(OUT/"quantum_trust_classifier_test.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["node_id","ground_truth_trust_label","quantum_predicted_probability","quantum_predicted_label"])
        for j,node_idx in enumerate(test_idx): w.writerow([node_ids_all[node_idx],int(y[node_idx]),float(qnn_probs[j]),int(y_pred[j])])
    result={
        "project":"Q-TRAC quantum trust-resolved adaptive clustering and routing prototype",
        "execution":"local state-vector quantum circuit simulation; no quantum hardware used",
        "seed":SEED,"iot_nodes":len(G),"iot_edges":G.number_of_edges(),"candidate_routes":len(paths),
        "quantum_trust_classifier_test_accuracy":qnn_accuracy,"quantum_trust_classifier_decision_threshold":float(threshold),
        "quantum_trust_classifier_test_precision":qnn_precision,"quantum_trust_classifier_test_recall":qnn_recall,
        "quantum_trust_classifier_test_f1":qnn_f1,"quantum_trust_classifier_training_loss":qnn_loss,
        "quantum_trust_classifier_optimizer_converged":qnn_converged,"classifier_test_nodes":int(len(test_idx)),
        "classifier_label_definition":"Synthetic binary trust label: weighted latent score 0.15*energy + 0.35*reliability + 0.25*stability + 0.25*history >= training-population median",
        "qaco_selected_route":qaco_idx,"qaoa_selected_route":qaoa_idx,"final_selected_route":chosen,
        "selected_route_nodes":rows[chosen]["nodes"],"selected_route_quantum_trust":rows[chosen]["quantum_trust"],
        "selected_route_energy_cost":rows[chosen]["energy_cost"],"selected_route_delay_cost":rows[chosen]["delay_cost"],
        "qaoa_expected_objective":qaoa_exp,"quantum_trust_mean":float(np.mean(list(trust.values()))),
        "quantum_trust_min":float(np.min(list(trust.values()))),"quantum_trust_max":float(np.max(list(trust.values()))),
        "note":"Prototype metrics are simulation outputs for the seeded synthetic network, not field measurements."
    }
    (OUT/"summary_results.json").write_text(json.dumps(result,indent=2))
    (OUT/"experiment_logs"/"run_metadata.json").write_text(json.dumps({"seed":SEED,"python":sys.version,"nodes":500,"shots_for_state_measurement":2048},indent=2))

    # 01 — quantum basis distribution with probability labels and top-state emphasis.
    fig,ax=canvas("Quantum state measurement profile","Four-qubit encoded route state • computational-basis outcomes","Basis state","Measurement probability")
    bars=ax.bar(np.arange(16),p0,color=[TEAL if i==int(np.argmax(p0)) else BLUE for i in range(16)],width=.72,zorder=3)
    annotate_bars(ax,bars,"{:.2f}",offset=3); ax.set_ylim(0,max(p0)*1.22); ax.set_xticks(range(16)); ax.set_xticklabels([f"|{i:04b}⟩" for i in range(16)],rotation=45)
    finish(fig,"figure_01_quantum_state_probabilities.png")

    # 02 — signed expectation values with zero reference.
    fig,ax=canvas("Qubit-wise Pauli-Z expectation","Measurement observable across the four encoded qubits","Qubit index","Expectation value ⟨Z⟩")
    bars=ax.bar([f"Q{i}" for i in range(4)],bloch,color=[TEAL if v>=0 else CORAL for v in bloch],width=.58,zorder=3)
    ax.axhline(0,color=NAVY,lw=1.2); ax.set_ylim(-1.12,1.12); annotate_bars(ax,bars,"{:.3f}",offset=5)
    finish(fig,"figure_02_qubit_z_expectations.png")

    # 03 — entropy response with filled area and maximum marker.
    xx=np.linspace(0,1,21); fig,ax=canvas("Entanglement entropy response","Reduced-state von Neumann entropy under feature encoding","Encoded feature parameter","Entropy (bits)")
    ax.plot(xx,entropy,color=PURPLE,marker="o",ms=5,mfc="white",mec=PURPLE,zorder=3); ax.fill_between(xx,entropy,alpha=.13,color=PURPLE)
    k=int(np.argmax(entropy)); ax.scatter([xx[k]],[entropy[k]],s=90,color=GOLD,edgecolor="white",zorder=4)
    ax.annotate(f"Peak {entropy[k]:.3f} bits",(xx[k],entropy[k]),xytext=(12,14),textcoords="offset points",fontweight="bold")
    finish(fig,"figure_03_entanglement_entropy.png")

    # 04 — noise robustness with uncertainty envelope.
    nxv=np.linspace(0,.5,11); fig,ax=canvas("Quantum-state fidelity under noise","Mean of 12 stochastic trials at each perturbation level","Noise probability","State fidelity")
    ax.plot(nxv,fidelity_noise,color=BLUE,marker="o",mfc="white",zorder=3); ax.fill_between(nxv,fidelity_noise,alpha=.12,color=BLUE)
    ax.set_ylim(0,1.04); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.annotate(f"Final: {fidelity_noise[-1]:.3f}",(nxv[-1],fidelity_noise[-1]),xytext=(-75,16),textcoords="offset points",fontweight="bold")
    finish(fig,"figure_04_quantum_fidelity_noise.png")

    # 05 — objective trajectory with start/end callouts.
    fig,ax=canvas("Variational objective trajectory","Parameterized QAOA-style state evolution over 60 iterations","Iteration","Expected objective")
    ax.plot(range(1,61),vqa,color=TEAL); ax.scatter([1,60],[vqa[0],vqa[-1]],s=65,color=[GOLD,CORAL],edgecolor="white",zorder=4)
    ax.annotate(f"Start {vqa[0]:.3f}",(1,vqa[0]),xytext=(10,12),textcoords="offset points")
    ax.annotate(f"End {vqa[-1]:.3f}",(60,vqa[-1]),xytext=(-65,12),textcoords="offset points")
    finish(fig,"figure_05_variational_objective_convergence.png")

    # 06 — depth comparison with direct labels.
    fig,ax=canvas("QAOA depth versus routing objective","Independent optimization runs at each circuit depth","QAOA layers (p)","Expected objective")
    bars=ax.bar([1,2,3,4],depth_vals,color=[BLUE,BLUE,TEAL,TEAL],width=.58,zorder=3); annotate_bars(ax,bars,"{:.3f}")
    ax.set_xticks([1,2,3,4]); finish(fig,"figure_06_qaoa_depth_objective.png")

    # 07 — QAOA probabilities, best route highlighted.
    fig,ax=canvas("QAOA route measurement distribution","Normalized probabilities across eight candidate paths","Candidate route","Probability")
    bars=ax.bar(np.arange(len(paths)),qaoa_probs,color=[GOLD if i==qaoa_idx else BLUE for i in range(len(paths))],zorder=3)
    annotate_bars(ax,bars,"{:.3f}"); ax.set_xticks(range(len(paths)),[f"R{i+1}" for i in range(len(paths))]); ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,"figure_07_qaoa_route_probabilities.png")

    # 08 — trust distribution with density and summary markers.
    tv=np.array(list(trust.values())); fig,ax=canvas("Quantum-derived node trust distribution","500 simulated IoT nodes • trust proxy from encoded quantum features","Quantum trust score","Node frequency")
    ax.hist(tv,bins=24,color=BLUE,alpha=.82,edgecolor="white",linewidth=.8,zorder=3)
    mean=float(np.mean(tv)); med=float(np.median(tv)); ax.axvline(mean,color=CORAL,ls="--",lw=2,label=f"Mean {mean:.3f}"); ax.axvline(med,color=GOLD,ls=":",lw=2.5,label=f"Median {med:.3f}")
    ax.legend(loc="upper left"); finish(fig,"figure_08_quantum_trust_distribution.png")

    # 09 and 10 — annotated fidelity heatmaps.
    fig,ax=plt.subplots(figsize=(9.5,7.2)); gradient_matrix(ax,overlap,"Pairwise quantum-state overlap","Candidate route","Candidate route")
    for i in range(overlap.shape[0]):
        for j in range(overlap.shape[1]): ax.text(j,i,f"{overlap[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if overlap[i,j]>.62 else NAVY)
    finish(fig,"figure_09_route_state_overlap.png")
    fig,ax=plt.subplots(figsize=(10,8)); gradient_matrix(ax,compat,"Quantum compatibility across a 16-node sample","Node index","Node index")
    for i in range(compat.shape[0]):
        for j in range(compat.shape[1]):
            if i==j or compat[i,j]>.88: ax.text(j,i,f"{compat[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if compat[i,j]>.62 else NAVY)
    finish(fig,"figure_10_quantum_cluster_compatibility.png")

    # 11 — temporal heatmap with selected route row accent via marker.
    fig,ax=plt.subplots(figsize=(10.5,6.5)); cmap=LinearSegmentedColormap.from_list("amp",["#F2F6FA","#79BFC2","#16A6A1","#14213D"])
    im=ax.imshow(amp_hist,aspect="auto",origin="lower",vmin=0,vmax=1,cmap=cmap)
    ax.set_title("Quantum-amplitude pheromone evolution",loc="left",pad=20)
    ax.set_xlabel("Candidate route"); ax.set_ylabel("Update iteration")
    ax.set_xticks(range(len(paths)),[f"R{i+1}" for i in range(len(paths))]); ax.set_yticks([0,4,9,14,19,24],[1,5,10,15,20,25])
    cb=fig.colorbar(im,ax=ax,pad=.025); cb.set_label("Measurement probability")
    finish(fig,"figure_11_quantum_amplitude_pheromone.png")

    # 12 — QACO distribution, selected route highlighted.
    fig,ax=canvas("Quantum-amplitude ACO route probabilities","Final measurement distribution after amplitude-pheromone updates","Candidate route","Probability")
    bars=ax.bar(np.arange(len(paths)),qaco_probs,color=[GOLD if i==qaco_idx else TEAL for i in range(len(paths))],zorder=3)
    annotate_bars(ax,bars,"{:.3f}"); ax.set_xticks(range(len(paths)),[f"R{i+1}" for i in range(len(paths))]); ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,"figure_12_qaco_measurement_probabilities.png")

    # 13 — feature encoding entropy curve, second view with annotated operating interval.
    fig,ax=canvas("Feature encoding and entanglement characteristics","Quantum feature-rotation sweep with a smoothed visual guide","Feature rotation parameter","Entanglement entropy (bits)")
    ax.plot(xx,entropy,color=PURPLE,lw=3); ax.scatter(xx,entropy,color=PURPLE,s=24,zorder=3)
    ax.axvspan(.25,.75,color=TEAL,alpha=.08,label="Central parameter interval"); ax.legend()
    finish(fig,"figure_13_feature_encoded_entanglement.png")

    # 14 — shot scaling log-log, reference inverse-square-root trend.
    fig,ax=canvas("Measurement precision versus shot budget","Empirical mean absolute probability error across 12 repetitions","Measurement shots (log scale)","Mean absolute probability error (log scale)")
    ax.loglog(shot_counts,shot_err,marker="o",ms=7,color=CORAL,mfc="white",label="Observed error")
    ref=shot_err[0]*np.sqrt(shot_counts[0]/np.array(shot_counts))
    ax.loglog(shot_counts,ref,ls="--",color=GREY,label="1/√N reference")
    ax.set_xticks(shot_counts,[str(x) for x in shot_counts]); ax.legend()
    finish(fig,"figure_14_shot_count_uncertainty.png")

    # 15 — circuit depth fidelity with point labels.
    fig,ax=canvas("Circuit-depth and state-fidelity profile","Entangling-chain depth proxy • four-qubit state preparation","Entangling layer count","State fidelity")
    ax.plot(depth_list,depth_fid,color=BLUE,marker="D",ms=7,mfc="white")
    for x,yv in zip(depth_list,depth_fid): ax.annotate(f"{yv:.3f}",(x,yv),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8,fontweight="bold")
    ax.set_xticks(depth_list); ax.set_ylim(0,1.06); ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,"figure_15_circuit_depth_fidelity.png")

    # 16 — compact metric dashboard with metric cards and scale.
    metrics=[qnn_accuracy,qnn_precision,qnn_recall,qnn_f1]; labels=["Accuracy","Precision","Recall","F1-score"]
    fig,ax=canvas("Variational quantum trust classifier — held-out metrics","100-node test split • labels are synthetic rule-derived trust classes","Evaluation metric","Score")
    bars=ax.bar(labels,metrics,color=[BLUE,TEAL,GOLD,PURPLE],width=.62,zorder=3)
    annotate_bars(ax,bars,"{:.1%}",offset=6); ax.set_ylim(0,1.12); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.text(.99,.96,"Synthetic labels — not real attack ground truth",transform=ax.transAxes,ha="right",va="top",fontsize=9,color=CORAL,fontweight="bold")
    finish(fig,"figure_16_quantum_trust_classifier_metrics.png")

    descriptions=[
    "Computational-basis measurement probabilities for the four-qubit encoded route state; the highest-probability basis outcome is highlighted.",
    "Pauli-Z expectation values for each encoded qubit, with positive and negative values distinguished.",
    "Reduced-state von Neumann entropy across the feature-encoding sweep; the maximum observed entropy is annotated.",
    "Mean ideal-versus-noisy state fidelity across 12 stochastic trials per noise probability.",
    "Expected objective trajectory across 60 parameterized state-evolution iterations; endpoints are annotated.",
    "Expected routing objective from independent QAOA optimization runs at circuit depths one through four.",
    "Normalized QAOA measurement probabilities across eight candidate routes; the most probable route is highlighted.",
    "Distribution of quantum-derived trust proxy scores for 500 simulated IoT nodes, with mean and median references.",
    "Annotated pairwise state-fidelity matrix for the eight candidate route encodings.",
    "Pairwise quantum-state fidelity matrix for a 16-node sample, with diagonal and high-compatibility cells annotated.",
    "Evolution of candidate-route measurement probabilities over 25 amplitude-pheromone update iterations.",
    "Final route measurement probabilities produced by the quantum-amplitude ACO routine.",
    "Entanglement entropy response to the feature rotation parameter, with the central sweep interval highlighted.",
    "Empirical measurement-probability error as shot count increases, compared with an inverse-square-root reference trend.",
    "State fidelity across entangling-depth configurations, with individual values annotated.",
    "Held-out classifier metrics against synthetic trust labels; this is not measured malicious-node detection accuracy."
    ]
    (OUT/"figure_captions.md").write_text("# Figure captions and interpretation\\n\\n"+"\\n".join(f"**Figure {i+1}.** {d}" for i,d in enumerate(descriptions)))
    return result

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
