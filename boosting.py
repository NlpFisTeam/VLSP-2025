import json

with open("results_together.json", "r", encoding='utf-8') as f:
    results = json.load(f)
    
with open("results_clustered.json", "r", encoding='utf-8') as f:
    clustered_results = json.load(f)
count = 0
submit = []
for idx, item in enumerate(results):
    
    cluster = clustered_results[idx].get("analysis").get("final_rerank_org_clusters")
    raw_relevant_law = clustered_results[idx].get("final_rerank_org")
    relevant_laws = item.get("relevant_laws", [])
    submit_item = {
        "qid": item.get("qid"),
        "relevant_laws": relevant_laws
    }
    list_aids = []
    for cluster_name, cluster_ in cluster.items():
        if cluster_.get("centroid_score") >= 0.94:
            list_aids.extend(cluster_.get("aids", []))
    smallest = raw_relevant_law[-1].get("score")
    if list_aids and len(list_aids) < len(submit_item.get("relevant_laws", [])) and not (len(list_aids) == 1 and len(submit_item.get("relevant_laws", [])) <= 2) and smallest < 0.67 :
        count+=1
        submit_item["relevant_laws"] = list_aids
            
    submit.append(submit_item)
    
            
with open("results.json", "w", encoding='utf-8') as f:
    json.dump(submit, f, ensure_ascii=False, indent=4)
            
print(count)