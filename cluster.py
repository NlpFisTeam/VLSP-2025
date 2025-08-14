import json
import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans
from tqdm import tqdm

def deduplicate_and_merge(data_list):
    """
    Gộp các aid trùng nhau và lấy score cao nhất (score_org)
    """
    aid_dict = {}
    
    for item in data_list:
        aid = item['aid']
        score_org = item.get('score_org', item.get('score', 0))  # Fallback to 'score' if 'score_org' doesn't exist
        
        if aid not in aid_dict or score_org > aid_dict[aid]['score_org']:
            aid_dict[aid] = {
                'aid': aid,
                'score_org': score_org,
                'query': item.get('query', ''),
                'law_id': item.get('law_id', ''),
                'content': item.get('content', ''),
                'semantic_score': item.get('semantic_score', 0)
            }
    
    return list(aid_dict.values())

def create_clusters(aids_scores, n_clusters=None):
    """
    Tạo các cụm dựa trên score_org
    """
    if len(aids_scores) == 0:
        return {}
    
    scores = np.array([item['score_org'] for item in aids_scores])
    if n_clusters is None:
        n_clusters = min(7, len(aids_scores))
    
    if len(aids_scores) == 1:
        clusters = {
            "cluster1": {
                "centroid_score": float(scores[0]),
                "std_deviation": 0.0,
                "variance": 0.0,
                "aids": [aids_scores[0]['aid']],
                "score_range": {
                    "min": float(scores[0]),
                    "max": float(scores[0])
                }
            }
        }
        return clusters
    
    scores_reshaped = scores.reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(scores_reshaped)
    
    # Tạo cụm
    clusters_data = defaultdict(list)
    for i, label in enumerate(cluster_labels):
        clusters_data[label].append(aids_scores[i])
    
    cluster_stats = []
    for label, items in clusters_data.items():
        scores_in_cluster = [item['score_org'] for item in items]
        centroid = np.mean(scores_in_cluster)
        cluster_stats.append((label, centroid, items))
    
    cluster_stats.sort(key=lambda x: x[1], reverse=True)
    
    clusters = {}
    for idx, (label, centroid, items) in enumerate(cluster_stats):
        items.sort(key=lambda x: x['score_org'], reverse=True)
        
        scores_in_cluster = [item['score_org'] for item in items]
        aids_in_cluster = [item['aid'] for item in items]
        
        std_dev = float(np.std(scores_in_cluster))
        variance = float(np.var(scores_in_cluster))
        
        cluster_name = f"cluster{idx + 1}"
        clusters[cluster_name] = {
            "centroid_score": round(float(centroid), 5),
            "std_deviation": round(std_dev, 5),
            "variance": round(variance, 5),
            "aids": aids_in_cluster,
            "score_range": {
                "min": round(float(min(scores_in_cluster)), 5),
                "max": round(float(max(scores_in_cluster)), 5)
            }
        }
    
    return clusters

def process_results_file(input_file, output_file):

    with open(input_file, "r", encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"Processing {len(results)} queries...")
    
    for result in tqdm(results):        
        if 'final_rerank_org' in result:
            merged_rerank_org = deduplicate_and_merge(result['final_rerank_org'])
            clusters_rerank_org = create_clusters(merged_rerank_org)
        else:
            clusters_rerank_org = {}
        
        result['analysis'] = {
            'final_rerank_org_clusters': clusters_rerank_org,
            'final_rerank_org_merged_count': len(clusters_rerank_org)
        }
    
    print(f"Saving results to {output_file}...")
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print("Processing completed!")

if __name__ == "__main__":
    input_file = "results.json"
    output_file = "results_clustered.json"

    process_results_file(input_file, output_file)
