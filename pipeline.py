from DatabaseConnector.elastic.elastic_connector import ElasticsearchConnector
from DatabaseConnector.milvus.milvus_connector import MilvusConnector
from OpenAITriton import AsyncOpenAITriton
from openai import OpenAI
from OpenAITriton import OpenAITriton
import asyncio
import json 
import nest_asyncio
from tqdm import tqdm
reranker = AsyncOpenAITriton(url="localhost:19201", model_version="1")
reranker_jina = AsyncOpenAITriton(url="localhost:19001", model_version="1")
client_embedding = OpenAITriton(url="localhost:9201", model_version="1")
rer_model = "bge-core"
rer_model_jina = "jina-rerank-core"
client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)
prompt = """
You are expert in Vietnamese legal, you have to read understand user's query and thinking what is need to answer that query then broken down into important components and aspects to make it easier to find relevant information
<input> 
user's query
<thinking>
1. Consider if the query is related to law, regulations, police operations, finance, ...?
2. If related:
2.1 Understand the situation, context, meaning of user's query
2.2 Breakdown the query into component and aspects
<return format>
return in json format only
```json
{
        "is_related": bool, true if user latest query is related to law, regulations, police operations, finance, ...; else false
        "domain": list[str], list of domains that exist or relevent in query return class domain in class list [Bộ máy hành chính, Tài chính nhà nước, Văn hóa - Xã hội, Tài nguyên - Môi trường, Bất động sản, Xây dựng - Đô thị, Thương mại, Thể thao - Y tế, Giáo dục, Thuế - Phí - Lệ Phí, Giao thông - Vận tải, Đầu tư, Lao động - Tiền lương, Công nghệ thông tin, Xuất nhập khẩu, Doanh nghiệp, Lĩnh vực khác, Quyền dân sự, Tiền tệ - Ngân hàng, Dịch vụ pháp lý, Bảo hiểm, Thủ tục Tố tụng, Vi phạm hành chính, Kế toán - Kiểm toán, Trách nhiệm hình sự, Sở hữu trí tuệ, Chứng khoán ,]"
        "topic-entities": List[str]. List of topics in domain that relate to query. max is 3 topics
        "key-entities": list[str]. list of key entities like action, entities or law entities like law, regulation, decree, etc. that important in query,
        "subjects":list[str]. List of the subjects to which the question refers or is directed, not return general subjects like "người",... .
        "planning": list[str]. Các bước nhỏ để tìm được câu trả lời cho câu hỏi gốc, các bước này nên là câu hỏi và câu hỏi đơn ý, nên bắt đầu với những câu hỏi làm rõ định nghĩa các đối tượng trong câu, mỗi câu hỏi không phải rõ ý có thể đứng độc lập mà vẫn chứa đầy đủ thông tin, tránh những từ có hàm ý như "đối tượng này" ...
        "optimal_query": str. optimal query to search in database to find relevant information, this query should be a question that can be used to search in database and no acronym.
        // ⚠️ Important note:
        // Do not infer or add any legal documents, laws, or clauses that are not explicitly mentioned in the user's query.
        // If no legal reference is mentioned in the query, return an empty list.
        return in Vietnamese only
        // NO acronym if exist must be in full form, do not use acronym
}
```
Return in json only, do not add any text. Ensure that all information strictly aligns with the user's query.
"""
mapping_acronym = {
    "TNDN": "Thu nhập doanh nghiệp",
    "BHXH": "Bảo hiểm xã hội",
    "BHYT": "Bảo hiểm y tế",
    "TTHC": "Thủ tục hành chính",
    "GPLX": "Giấy phép lái xe",
    "CMND": "Chứng minh nhân dân",
    "CCCD": "Căn cước công dân",
}

elastic_connector = ElasticsearchConnector(
    hostname="http://localhost:8801",
    username="elastic",
    password="empty"
)

milvus_connector = MilvusConnector(
    uri="http://localhost:19530",  # type: ignore
    token="root:Milvus",  # type: ignore
    db_name="hoailb_dev",  # type: ignore
)

path_train = "data/train.json"
with open(path_train, "r", encoding='utf-8') as f:
    train_data = json.load(f)
    
with open("data/private_test.json", "r", encoding='utf-8') as f:
    test_data = json.load(f)

  
result_decompose = []
with open("/home/ubuntu/hoailb3/Master/vlsp/result_decomposed.json", "r", encoding='utf-8') as f:
    result_decompose = json.load(f)
mapping_id_qid = {}
for sample in result_decompose:
    mapping_id_qid[sample["qid"]] = sample.get("decomposed")
list_id_low_max_score = []
for sample in result_decompose:
    list_id_low_max_score.append(sample["qid"])
# mapping_id_qid[14581]
list_result_milvus = []
with open ("/home/ubuntu/hoailb3/Master/vlsp/data/mapping_docname_norm.json", "r", encoding='utf-8') as f:
    mapping_doc = json.load(f)
list_law = []

def rerank(query, result, top_n=15):
    nest_asyncio.apply()
    documents = []
    for record in result:
        doc = ""
        doc += mapping_doc[record["law_id"]].get("name", "") + "\n"
        doc += "header: " + record["header"] + "\n"
        if record["summary"] and len(record["summary"].split(" ")) <= len(record["content"].split(" ")) :
            doc += record["summary"] + "\n"
        doc += record["content"] + "\n"
        documents.append(doc if doc else "None")
    try:
        result_index = asyncio.run(
            reranker.rerank(
                query=query,
                documents=documents,
                model=rer_model,
                top_n=top_n
            )
        )
    except Exception as e:
        print(f"Error during reranking: {e}")
        
    predict_laws_detail = []
    
    # result = 
    
    for id in result_index.results:
    # for record in result:
        record = result[id.index]
        doc = ""
        doc += mapping_doc[record["law_id"]].get("name", "") + "\n"
        doc += "header: " +record["header"] + "\n"
        if record["summary"] and len(record["summary"].split(" ")) < len(record["content"].split(" ")) :
            doc += record["summary"] + "\n"
        doc += record["content"] + "\n"
        predict_laws_detail.append(
            {
                "query": query,
                "aid": record["aid"],
                "law_id": record["law_id"],
                "score": id.relevance_score,
                "semantic_score": record['distance'],
                "content": doc
            }
        )
    return predict_laws_detail

def retrieve_law(query, top_rr = 15):
    query = normalize_query(query)
    embedding_query = client_embedding.create_embedding(input=[query], model="embedding")
    result = milvus_connector.search_records(
        collection_name="vlsp_chunks_bge",
        query_vector=embedding_query.data[0].embedding,
        limit=500,
        output_fields=["law_id", "content", "aid", "header", "summary"],
        vector_field="vector_content",
        search_params={
            "M": 128, # Maximum number of neighbors each node can connect to in the graph
            "efConstruction": 200
        }
    )
    return result
    

def normalize_query(query):
    # Normalize the query by removing unnecessary parts and replacing acronyms with full forms
    for acronym, full_form in mapping_acronym.items():
        query = query.replace(acronym, full_form)
    return query.strip()

for query in tqdm(test_data):

    question = query["question"]
    question = normalize_query(question)
    
    if query["qid"] in list_id_low_max_score:
        result_des = mapping_id_qid.get(query["qid"], None)
    else:
        result_des = None
        
    if result_des is not None:
        planning = result_des.get("planning", [])
        question = result_des.get("optimal_query", question)
        if question not in planning:
            planning.append(question) 
    else:
        planning = [question]
    
    new_planning = []
    predict_laws_detail_each_query = {}
    for step in planning:
        if step != question and step not in new_planning:
            new_planning.append(step)
        
    # print(new_planning)
    # retrieve each step in planning
    final_rerank = []
    # new_planning = []
    if new_planning:
        for step_query in tqdm(new_planning):
            result_retrieve = retrieve_law(step_query, top_rr=30)
            result_rerank = rerank(step_query, result_retrieve, top_n=30)
            predict_laws_detail_each_query[step_query] = result_rerank
        
        list_doc_retrieved = []
        list_doc_content = []
        for step_query, list_records in predict_laws_detail_each_query.items():
            for record in list_records:
                if record["content"] not in list_doc_content:
                    list_doc_content.append(record["content"])
                    list_doc_retrieved.append({
                        "query": step_query,
                        "aid": record["aid"],
                        "law_id": record["law_id"],
                        "score": record["score"],
                        "semantic_score": record['semantic_score'],
                        "content": record["content"]
                    })
        
        try:
            result_index = asyncio.run(reranker.rerank(
                    query=question,
                    documents=list_doc_content,
                    model=rer_model,
                    top_n=50
                )
            )
            for ind in result_index.results:
                record_retrieved = list_doc_retrieved[ind.index]
                record_retrieved["score_org"] = ind.relevance_score
                final_rerank.append(
                    record_retrieved
                )
            # final_rerank = [list_doc_retrieved[id.index] for id in result_index.results] if result_index else []
        except Exception as e:
            print(f"Error during reranking: {e}")
            final_rerank = list_doc_retrieved

    # print(final_rerank)
    result_retrieve = retrieve_law(question, top_rr=30)
    rerank_result = rerank(question, result_retrieve, top_n=30)
    # print(result_retrieve)
    final_rerank_org = rerank_result
    for chunk in final_rerank_org:
        if chunk["score"] > 0.75:
            final_rerank_org.append(chunk)
            

    list_result_milvus.append({
        "id": query["qid"],
        "query": query["question"],
        "relevant_law": [],
        "optimal_query": question,
        "planning": planning,
        "final_rerank_org": final_rerank_org,
    })
    
    
def convert_to_serializable(obj):
    if hasattr(obj, '__iter__') and not isinstance(obj, (str, dict)):
        return list(obj)
    return obj

# Convert the final_result to ensure all array fields are serializable
serializable_result = []
for item in list_result_milvus:
    serializable_item = item.copy()
    # serializable_item["final_rerank_org"] = []
    serializable_result.append(serializable_item)

with open("results.json", "w", encoding='utf-8') as f:
    json.dump(serializable_result, f, ensure_ascii=False, indent=4)