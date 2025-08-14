from DatabaseConnector.milvus.milvus_connector import MilvusConnector
from tqdm import tqdm
from glob import glob
import json
from pymilvus import CollectionSchema, FieldSchema, DataType
from OpenAITriton import OpenAITriton

milvus_connector = MilvusConnector(
    uri="http://localhost:19530",  # type: ignore
    token="root:Milvus",  # type: ignore
    db_name="hoailb_dev",  # type: ignore
)
doc_collection = "documents"
chunks_collection = "vlsp_chunks_bge"

milvus_connector = MilvusConnector(
    uri="http://localhost:19530",  # type: ignore
    token="root:Milvus",  # type: ignore
    db_name="hoailb_dev",  # type: ignore
)
doc_collection = "documents"
chunks_collection = "vlsp_chunks_bge"

document_schema = CollectionSchema(
    fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="aid", dtype=DataType.INT64, max_length=65535),
        FieldSchema(name="law_id", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="header", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="summary", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="augment", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True, nullable=True),
        FieldSchema(name="vector_content", dtype=DataType.FLOAT_VECTOR, dim=1024),
        FieldSchema(name="vector_summary", dtype=DataType.FLOAT_VECTOR, dim=1024),
    ],
    enable_dynamic_field=True,
)

_schema = CollectionSchema(
    fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="law_id", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="purpose", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1024),
    ],
    enable_dynamic_field=True,
)

query_schema = CollectionSchema(
    fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="relevant_laws", dtype=DataType.ARRAY, element_type=DataType.INT64, max_capacity=1000),
        FieldSchema(name="question", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1024),

    ]
)


index_params = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {
        "M": 128,
        "efConstruction": 360
    }
}
milvus_connector.create_collection(
    collection_name=chunks_collection,
    schema=document_schema,
    index_params=index_params,
    vector_field=["vector_content", "vector_summary"],  
)

client = OpenAITriton(url="localhost:9201", model_version="1")

def create_embeddings_batch(texts, batch_size=64):
    """Create embeddings in batches for better performance"""
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Creating embeddings"):
        batch = texts[i:i + batch_size]
        try:
            # Create embeddings for the batch
            vector_response = client.create_embedding_batch(model="embedding", input=batch)
            batch_embeddings = [item.embedding for item in vector_response.data]
            embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"Error creating embeddings for batch {i//batch_size + 1}: {e}")
            # Fallback: create embeddings one by one for this batch
            for text in batch:
                try:
                    vector_response = client.create_embedding_batch(model="embedding", input=[text])
                    embeddings.append(vector_response.data[0].embedding)
                except Exception as fallback_e:
                    print(f"Error creating embedding for individual text: {fallback_e}")
                    # Use a zero vector as fallback
                    embeddings.append([0.0] * 1024)
    
    return embeddings

def prepare_texts_for_embedding(data, mapping, mapping_docname):
    """Prepare all texts that need embedding"""
    content_texts = []
    summary_texts = []
    items_with_header_summary = []
    items_without_header_summary = []
    
    for item in data:
        law_id = item.get("law_id", "")
        aug = mapping.get(item["aid"], {})
        law_name = mapping_docname.get(law_id, {}).get("name", "")
        law_purpose = mapping_docname.get(law_id, {}).get("purpose", "")
        header = aug.get("header", "")
        summary = aug.get("summary", "")
        
        item['header'] = header
        item['summary'] = summary
        item["augment"] = ""
        
        if header and summary:
            content = law_name + "\n" + law_purpose + "\n" + header + "\n" + item["content"]
            summary_content = law_name + "\n" + law_purpose + "\n" + summary
            content_texts.append(content)
            summary_texts.append(summary_content)
            items_with_header_summary.append(item)
        else:
            content_texts.append(item["content"])
            summary_texts.append(item["content"])  # Use same text for both vectors
            item["header"] = ""
            item["summary"] = ""
            items_without_header_summary.append(item)
    
    return content_texts, summary_texts, items_with_header_summary, items_without_header_summary

with open("data/train.json", "r", encoding='utf-8') as f:
    train_data = json.load(f)
    
with open("data/mapping_docname_norm.json", "r", encoding='utf-8') as f:
    mapping_docname = json.load(f)
list_file_chunks = glob("/home/ubuntu/hoailb3/Master/vlsp/leaf_chunks/*.json")
with open("data/mapping_docname_norm.json", "r", encoding='utf-8') as f:
    mapping_docname = json.load(f)
with open("/home/ubuntu/hoailb3/Master/vlsp/aug_chunks/legal_corpus.json", "r") as f:
    raw_aid_header = json.load(f)
mapping = {}
for sample in raw_aid_header:
    augment = sample["augment"]
    if augment:
        try:
            augment = augment.replace("```json", "").replace("```", "")
            augment = json.loads(augment)
            header = augment.get("header", "")
            summary = augment.get("summary", "")
        except:
            augment = augment.replace("```json", "").replace("```", "")
            parts = augment.split("\n")
            header = ""
            summary = ""
            for part in parts:
                if part.startswith("header:"):
                    header = part.replace("\"header\":", "").strip()
                elif part.startswith("summary:"):
                    summary = part.replace("\"summary\":", "").strip()
    else:
        header = ""
        summary = ""
    mapping[sample["aid"]] = {
        "header": header,
        "summary": summary,
        "law_id": sample["law_id"],
        "content": sample["content"]
    }
def process_files():
    """Process files with batched embedding generation"""
    for file in tqdm(list_file_chunks, desc="Processing files"):
        with open(file) as f:
            data = json.load(f)
        
        print(f"Processing {len(data)} items from {file}")
        
        # Prepare all texts for embedding
        content_texts, summary_texts, items_with_header_summary, items_without_header_summary = prepare_texts_for_embedding(
            data, mapping, mapping_docname
        )
        
        # Create embeddings in batches
        print("Creating content embeddings...")
        content_embeddings = create_embeddings_batch(content_texts, batch_size=64)
        
        print("Creating summary embeddings...")
        summary_embeddings = create_embeddings_batch(summary_texts, batch_size=64)
        
        # Assign embeddings back to items
        insert_data = []
        for i, item in enumerate(data):
            item["vector_content"] = content_embeddings[i]
            item["vector_summary"] = summary_embeddings[i]
            insert_data.append(item)
        
        # Insert data in batches
        batch_pushing = 4000
        for i in tqdm(range(0, len(insert_data), batch_pushing), desc="Inserting to Milvus"):
            if i + batch_pushing > len(insert_data):
                batch = insert_data[i:]
            else:
                batch = insert_data[i:i + batch_pushing]
            print(f"Inserting {len(batch)} records from {file} to {chunks_collection}")
            status = milvus_connector.insert_records(
                collection_name=chunks_collection,
                records=batch
            )
            print(status)

process_files()
