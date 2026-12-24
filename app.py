from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
GRAPHS = ROOT / 'graphs'

st.set_page_config(page_title='Q-TRAC | IoT Trust & Routing', page_icon='🛰️', layout='wide', initial_sidebar_state='expanded')

st.markdown('''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#eaf1ff; --muted:#9aabc5; --panel:#111d31; --line:rgba(164,190,226,.13); }
.stApp { background: radial-gradient(ellipse at 12% 0%, #18375a 0%, #0b1424 42%, #080f1b 100%); color:var(--ink); font-family:'DM Sans',sans-serif; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101d31,#0b1422); border-right:1px solid var(--line); }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
.hero { padding:1.6rem 1.8rem; border:1px solid rgba(91,180,255,.24); border-radius:22px; background:linear-gradient(115deg,rgba(31,86,132,.42),rgba(20,34,57,.78)); box-shadow:0 18px 60px rgba(0,0,0,.20); margin-bottom:1.25rem; }
.eyebrow { color:#6edbd1; font-size:.76rem; font-weight:700; letter-spacing:.18em; text-transform:uppercase; }
.hero h1 { font-size:2.35rem; margin:.25rem 0 .3rem 0; color:#f4f8ff; }
.hero p { color:#b7c7dc; margin:0; font-size:1rem; }
.kpi { background:linear-gradient(145deg,rgba(24,42,67,.96),rgba(14,26,43,.96)); border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; min-height:112px; box-shadow:0 10px 26px rgba(0,0,0,.12); }
.kpi-label { color:#9eb2cc; font-size:.78rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }
.kpi-value { color:#f4f8ff; font-family:'Space Grotesk'; font-size:1.85rem; font-weight:700; margin-top:.22rem; }
.kpi-note { color:#71d9ce; font-size:.76rem; margin-top:.1rem; }
.section-head { display:flex; align-items:center; gap:.6rem; margin:1.6rem 0 .75rem 0; color:#eef5ff; font-family:'Space Grotesk'; font-weight:700; font-size:1.2rem; }
.panel { background:rgba(16,29,48,.78); border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem; }
.note { color:#aabbd1; font-size:.86rem; line-height:1.55; }
div[data-testid="stMetric"] { background:rgba(18,34,55,.86); border:1px solid var(--line); padding:13px 16px; border-radius:14px; }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:rgba(12,23,39,.65); padding:7px; border-radius:14px; }
.stTabs [data-baseweb="tab"] { border-radius:10px; color:#aebed3; }
.stTabs [aria-selected="true"] { background:#1d4164 !important; color:white !important; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; }
small, .muted { color:#9aabc5; }
</style>
''', unsafe_allow_html=True)

@st.cache_data
def load_data():
    summary = json.loads((RESULTS/'summary_results.json').read_text())
    nodes = pd.read_csv(RESULTS/'node_quantum_trust.csv')
    routes = pd.read_csv(RESULTS/'route_quantum_metrics.csv')
    preds = pd.read_csv(RESULTS/'quantum_trust_classifier_test.csv')
    return summary, nodes, routes, preds

try:
    summary, nodes, routes, preds = load_data()
except Exception as exc:
    st.error(f'Could not load project results: {exc}')
    st.info('Run the experiment first: python experiments/run_all_experiments.py')
    st.stop()

with st.sidebar:
    st.markdown('## 🛰️ Q-TRAC')
    st.caption('Quantum-inspired trust-aware IoT routing')
    page = st.radio('NAVIGATION', ['Executive Overview','Network Intelligence','Routing Lab','Quantum Research','Figure Gallery','About & Limitations'], label_visibility='collapsed')
    st.divider()
    st.markdown('**Experiment profile**')
    st.write(f"Nodes · **{summary['iot_nodes']:,}**")
    st.write(f"Links · **{summary['iot_edges']:,}**")
    st.write(f"Seed · **{summary['seed']}**")
    st.caption('Local simulation • synthetic network')
    st.divider()
    st.caption('Q-TRAC prototype dashboard | Research demonstrator')

st.markdown('''<div class="hero"><div class="eyebrow">Research control center · 500-node IoT simulation</div><h1>Q-TRAC Intelligence Dashboard</h1><p>Quantum-inspired trust analysis, adaptive route selection and experiment observability — in one interactive workspace.</p></div>''', unsafe_allow_html=True)

if page == 'Executive Overview':
    st.markdown('<div class="section-head">◈ System snapshot</div>', unsafe_allow_html=True)
    cols=st.columns(4)
    kpis=[('IoT NODES',f"{summary['iot_nodes']:,}",'Synthetic network'),('NETWORK LINKS',f"{summary['iot_edges']:,}",'Connected edges'),('TEST ACCURACY',f"{summary['quantum_trust_classifier_test_accuracy']*100:.1f}%",'Synthetic trust labels'),('SELECTED ROUTE TRUST',f"{summary['selected_route_quantum_trust']:.3f}",'Mean trust proxy along route')]
    for c,(label,value,note) in zip(cols,kpis):
        c.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',unsafe_allow_html=True)
    left,right=st.columns([1.35,1])
    with left:
        st.markdown('<div class="section-head">◈ Trust score distribution</div>',unsafe_allow_html=True)
        fig=px.histogram(nodes,x='quantum_trust_score',nbins=28, color_discrete_sequence=['#38c7bd'], opacity=.9)
        fig.add_vline(x=nodes.quantum_trust_score.mean(),line_dash='dash',line_color='#f4bd58',annotation_text=f"Mean {nodes.quantum_trust_score.mean():.3f}")
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=10,r=10,t=25,b=10),height=330,xaxis_title='Quantum trust proxy',yaxis_title='Number of nodes')
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown('<div class="section-head">◈ Selected route</div>',unsafe_allow_html=True)
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown(f"**Route ID:** R{int(summary['final_selected_route'])+1:02d}  \n**Trust proxy:** {summary['selected_route_quantum_trust']:.4f}  \n**Energy cost:** {summary['selected_route_energy_cost']:.3f}  \n**Delay cost:** {summary['selected_route_delay_cost']:.3f}")
        route_nodes=str(summary['selected_route_nodes']).split('-')
        st.markdown('**Hop sequence**')
        st.code('  →  '.join(route_nodes),language=None)
        st.markdown('</div>',unsafe_allow_html=True)
        st.markdown('<div class="section-head">◈ Classifier performance</div>',unsafe_allow_html=True)
        metric_df=pd.DataFrame({'Metric':['Precision','Recall','F1'],'Score':[summary['quantum_trust_classifier_test_precision'],summary['quantum_trust_classifier_test_recall'],summary['quantum_trust_classifier_test_f1']]})
        fig=px.bar(metric_df,x='Metric',y='Score',text=metric_df.Score.map(lambda x:f'{x:.3f}'),color='Metric',color_discrete_sequence=['#3b82b9','#36b8ad','#9278d2'])
        fig.update_layout(template='plotly_dark',showlegend=False,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=5,r=5,t=10,b=5),height=230,yaxis=dict(range=[0,1]))
        st.plotly_chart(fig,use_container_width=True)
    st.info('Interpretation: the reported classifier score measures agreement with synthetic rule-generated trust labels. It is not real-world attack-detection accuracy.')

elif page == 'Network Intelligence':
    st.markdown('<div class="section-head">◈ Node-level trust explorer</div>',unsafe_allow_html=True)
    low,high=st.slider('Trust score range',0.0,1.0,(0.0,1.0),0.01)
    view=nodes[nodes.quantum_trust_score.between(low,high)]
    a,b,c=st.columns(3); a.metric('Visible nodes',f'{len(view):,}'); b.metric('Mean trust',f'{view.quantum_trust_score.mean():.3f}' if len(view) else '—'); c.metric('Median trust',f'{view.quantum_trust_score.median():.3f}' if len(view) else '—')
    fig=px.scatter(view,x='node_id',y='quantum_trust_score',color='quantum_trust_score',color_continuous_scale=['#e87968','#e9bd62','#36c6b7'],hover_data=['node_id'])
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=390,margin=dict(l=10,r=10,t=20,b=10),coloraxis_colorbar_title='Trust')
    st.plotly_chart(fig,use_container_width=True)
    st.markdown('**Node records**')
    st.dataframe(view.sort_values('quantum_trust_score',ascending=False),use_container_width=True,height=340)
    st.download_button('⬇ Download filtered node data',view.to_csv(index=False).encode(),file_name='qtrac_filtered_node_trust.csv',mime='text/csv')

elif page == 'Routing Lab':
    st.markdown('<div class="section-head">◈ Candidate route comparison</div>',unsafe_allow_html=True)
    metric=st.selectbox('Rank routes by',['normalized_quantum_objective','quantum_trust','energy_cost','delay_cost','hops'],format_func=lambda x:{'normalized_quantum_objective':'Combined objective (lower is better)','quantum_trust':'Trust proxy (higher is better)','energy_cost':'Energy cost (lower is better)','delay_cost':'Delay cost (lower is better)','hops':'Hop count (lower is better)'}[x])
    asc=metric!='quantum_trust'
    ordered=routes.sort_values(metric,ascending=asc)
    fig=px.bar(ordered,x=ordered.route_id.astype(str),y=metric,color='route_id',text_auto='.3f',hover_data=['hops','energy_cost','delay_cost','quantum_trust'])
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=370,showlegend=False,margin=dict(l=10,r=10,t=20,b=10),xaxis_title='Candidate route ID',yaxis_title=metric.replace('_',' ').title())
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(ordered,use_container_width=True,hide_index=True)
    chosen=int(summary['final_selected_route']); row=routes.loc[routes.route_id==chosen].iloc[0]
    st.success(f"Selected route: R{chosen+1:02d} · trust {row.quantum_trust:.3f} · energy {row.energy_cost:.3f} · delay {row.delay_cost:.3f}")
    st.download_button('⬇ Download route metrics',routes.to_csv(index=False).encode(),file_name='qtrac_route_metrics.csv',mime='text/csv')

elif page == 'Quantum Research':
    st.markdown('<div class="section-head">◈ Quantum model evaluation</div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3); c1.metric('QNN test precision',f"{summary['quantum_trust_classifier_test_precision']:.3f}"); c2.metric('QNN test recall',f"{summary['quantum_trust_classifier_test_recall']:.3f}"); c3.metric('QNN test F1',f"{summary['quantum_trust_classifier_test_f1']:.3f}")
    st.markdown('**Held-out classifier predictions**')
    fig=px.scatter(preds,x='node_id',y='quantum_predicted_probability',color='ground_truth_trust_label',symbol='quantum_predicted_label',color_discrete_sequence=['#e87968','#35c4b7'],hover_data=['quantum_predicted_probability'])
    fig.add_hline(y=summary['quantum_trust_classifier_decision_threshold'],line_dash='dash',line_color='#f2bd59',annotation_text='Training-selected threshold')
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=380,margin=dict(l=10,r=10,t=20,b=10),yaxis_title='Predicted trust probability')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(preds,use_container_width=True,height=280)
    st.download_button('⬇ Download held-out predictions',preds.to_csv(index=False).encode(),file_name='qtrac_classifier_predictions.csv',mime='text/csv')
    st.markdown('**Experiment configuration**')
    st.json({'seed':summary['seed'],'nodes':summary['iot_nodes'],'edges':summary['iot_edges'],'candidate_routes':summary['candidate_routes'],'test_nodes':summary['classifier_test_nodes'],'decision_threshold':summary['quantum_trust_classifier_decision_threshold'],'execution':summary['execution']})

elif page == 'Figure Gallery':
    st.markdown('<div class="section-head">◈ Publication-style experiment figures</div>',unsafe_allow_html=True)
    files=sorted(GRAPHS.glob('*.png'))
    if not files: st.warning('No figures found. Run the experiment pipeline first.')
    for start in range(0,len(files),2):
        cols=st.columns(2)
        for col,path in zip(cols,files[start:start+2]):
            with col:
                st.markdown(f'**{path.stem.replace("figure_","Figure ").replace("_"," ").title()}**')
                st.image(str(path),use_container_width=True)
                st.download_button('Download PNG',path.read_bytes(),file_name=path.name,mime='image/png',key=f'dl_{path.name}')

else:
    st.markdown('<div class="section-head">◈ Project description</div>',unsafe_allow_html=True)
    st.markdown('''Q-TRAC is a research prototype combining quantum-inspired trust scoring, adaptive candidate-route selection and a compact QAOA-style optimization routine for a generated IoT network. The dashboard reads the experiment outputs saved under `results/`; it does not independently rerun the simulation.''')
    st.markdown('<div class="section-head">◈ Scientific scope and limitations</div>',unsafe_allow_html=True)
    st.warning('This is a simulation demonstrator, not a deployed IoT network or a validated cybersecurity product.')
    st.markdown('''
- The quantum operations are simulated with a custom local NumPy state-vector implementation; no quantum hardware is used.
- The 500-node topology and node attributes are synthetic.
- Trust labels are generated from a weighted rule over synthetic attributes. The classifier score is agreement with those labels, not real-world malicious-node detection performance.
- The QAOA-style routine evaluates a small candidate-route set, not every possible path in the graph.
- No quantum speedup, security guarantee or claim of research novelty is established by these experiments alone.
- Stronger validation requires real labelled IoT data, realistic attack scenarios, classical baselines, multiple seeds and uncertainty estimates.
    ''')
    st.markdown('**Run commands**')
    st.code('python -m pip install -r requirements.txt\npython experiments/run_all_experiments.py\nstreamlit run app.py',language='powershell')

st.markdown('<div style="border-top:1px solid rgba(164,190,226,.13);margin-top:2rem;padding-top:1rem;color:#8297b4;font-size:.76rem">Q-TRAC · Quantum-inspired IoT routing research prototype · All displayed values are loaded from the included local experiment outputs.</div>',unsafe_allow_html=True)
