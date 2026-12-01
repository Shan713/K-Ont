import json,gzip,statistics as st
H=r"C:/Users/Shantharam P/Documents/GitHub/K-Ont"
rows={r["id"]:r for s in("train","val","test") for r in json.load(gzip.open(H+f"/data/crystallm/kg_corpus_{s}.json.gz","rt",encoding="utf-8"))}
ext={r["id"]:r for r in json.load(gzip.open(H+"/data/crystallm/kg_ext_pool.json.gz","rt",encoding="utf-8"))} if True else {}
S=json.load(open(H+"/data/crystallm/kg_ext_scores.json")); C=json.load(open(H+"/data/crystallm/kg_ext_candidates.json"))
print(list(C["mp-10180"].keys()))
allr={**ext,**rows}
cov,unc=[],[]; top1sg=[0,0]
for t in S:
    cs=[c for c in C[t]["base"] if c in S[t]]
    if not cs: continue
    cs.sort(key=lambda c:-S[t][c])
    has=any(allr[c]["space_group"]==rows[t]["space_group"] for c in cs)
    gap=S[t][cs[0]]-(S[t][cs[1]] if len(cs)>1 else -1)
    (cov if has else unc).append((S[t][cs[0]],gap,len(cs)))
    if has: top1sg[0]+=allr[cs[0]]["space_group"]==rows[t]["space_group"]; top1sg[1]+=1
print(len(cov),len(unc), "top1 SG right among covered",top1sg)
for i,n in ((0,"top1 score"),(1,"gap"),(2,"ncand")):
    a=[x[i] for x in cov]; b=[x[i] for x in unc]
    auc=sum((x>y)+0.5*(x==y) for x in a for y in b)/(len(a)*len(b))
    print(n, round(st.median(a),3), round(st.median(b),3), "AUC",round(auc,3))
# abstain curve: lowest top-1-score quintile
allv=sorted([(x[0],1) for x in cov]+[(x[0],0) for x in unc])
n=len(allv)
for q in (0.1,0.2,0.3):
    k=int(q*n); print(q, "uncovered share in lowest", round(100*sum(1-v for _,v in allv[:k])/k,1), "overall", round(100*len(unc)/n,1))
# by family / crystal system of uncovered
import collections
u=[t for t in S if not any(allr[c]["space_group"]==rows[t]["space_group"] for c in C[t]["base"])]
print(collections.Counter(rows[t]["crystal_system"] for t in u).most_common(), collections.Counter(rows[t]["crystal_system"] for t in S).most_common())
print(st.median(len(C[t]["base"]) for t in u), st.median(len(C[t]["base"]) for t in S), sum(len(C[t]["base"])<=5 for t in u), sum(len(C[t]["base"])<=5 for t in S))
