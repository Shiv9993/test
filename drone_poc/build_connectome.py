"""Extract the looming / escape sub-circuit from the Janelia maleCNS v0.9 connectome.

Source (public, no token): gs://flyem-male-cns/v0.9/connectome-data/flat-connectome/
  - body-annotations-male-cns-v0.9-minconf-0.5.feather
  - body-neurotransmitters-male-cns-v0.9.feather
  - connectome-weights-male-cns-v0.9-minconf-0.5.feather  (1.1 GB)

Output: connectome_looming.npz with neuron list, types, sides, signs and a sparse
signed weight list (synapse counts >= MIN_SYN) among the selected neurons.
"""
import sys, numpy as np, pandas as pd, pyarrow.feather as feather, pyarrow.compute as pc, pyarrow as pa

D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "connectome_looming.npz"
MIN_SYN = 5

VPN_TYPES = ["LPLC2", "LC4", "LPLC1", "LC6", "LC16", "LPLC4"]           # visual projection (looming / small-object / motion)
DN_TYPES = ["DNp01", "DNp02", "DNp03", "DNp04", "DNp05", "DNp06", "DNp11", "DNp35", "DNa02"]  # escape / steering descending
TYPES = VPN_TYPES + DN_TYPES

ann = pd.read_feather(f"{D}/body-annotations-male-cns-v0.9-minconf-0.5.feather")
sel = ann[ann.type.isin(TYPES) & ann.somaSide.isin(["L", "R"])][["bodyId", "type", "somaSide"]].copy()
sel = sel.sort_values(["type", "somaSide", "bodyId"]).reset_index(drop=True)
nt = pd.read_feather(f"{D}/body-neurotransmitters-male-cns-v0.9.feather")[["body", "consensus_nt", "celltype_predicted_nt"]]
sel = sel.merge(nt, left_on="bodyId", right_on="body", how="left")
ntc = sel.consensus_nt.fillna(sel.celltype_predicted_nt).fillna("acetylcholine")
# Drosophila convention: ACh excitatory; GABA and glutamate (GluCl) inhibitory; others treated as excitatory.
sign = np.where(ntc.isin(["gaba", "glutamate"]), -1.0, 1.0)

ids = sel.bodyId.to_numpy()
t = feather.read_table(f"{D}/connectome-weights-male-cns-v0.9-minconf-0.5.feather")
idset = pa.array(ids)
mask = pc.and_(pc.is_in(t["body_pre"], value_set=idset), pc.is_in(t["body_post"], value_set=idset))
e = t.filter(mask).to_pandas()
e = e[e.weight >= MIN_SYN]
idx = {b: i for i, b in enumerate(ids)}
pre = e.body_pre.map(idx).to_numpy(); post = e.body_post.map(idx).to_numpy(); w = e.weight.to_numpy().astype(np.float32)

np.savez_compressed(OUT, body=ids, type=sel.type.to_numpy().astype("U8"), side=sel.somaSide.to_numpy().astype("U1"),
                    nt=ntc.to_numpy().astype("U16"), sign=sign.astype(np.float32), pre=pre.astype(np.int32),
                    post=post.astype(np.int32), w=w, vpn_types=np.array(VPN_TYPES), dn_types=np.array(DN_TYPES))
print(f"neurons={len(ids)} edges(>= {MIN_SYN} syn)={len(w)} total_syn={int(w.sum())}")
ty = sel.type.to_numpy()
agg = pd.DataFrame({"pre": ty[pre], "post": ty[post], "w": w}).groupby(["pre", "post"]).w.sum().unstack(fill_value=0)
print("type->type synapses (rows=pre):"); print(agg.astype(int).to_string())
print("NT by type:"); print(pd.crosstab(sel.type, ntc).to_string())
