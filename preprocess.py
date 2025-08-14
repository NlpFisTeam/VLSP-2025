import json
from tqdm import tqdm
import re
from DocumentTreeConstruct.base.token_counter import TokenCounter
from DocumentTreeConstruct.base.tree_construct import TreeConstruct
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=2048,
    chunk_overlap=1024,
    separators = ["\n\n", "\n", "\t\t", "\t", " " ""]  # Adjust separators as needed
)
counter = TokenCounter(model_name="gpt-4")
path_corpus = "data/legal_corpus.json"
print(f"Loading corpus from {path_corpus}...")
with open(path_corpus) as f:
    corpus = json.load(f)
    
def normalize_and_split(text):
    def replace_func(match):
        inner = match.group(1)
        parts = inner.split('\t\t')
        joined = ''.join(parts)
        return f"\n\n({joined})"
    
    text = re.sub(r'\(\s*([^\n()]*?\t\t[^\n()]*?)\s*\)', replace_func, text)
    # print([text])
    quoted_blocks = []
    placeholder_map = {}

    def extract_quotes(match):
        content = match.group(0)
        placeholder = f"__QUOTE_BLOCK_{len(quoted_blocks)}__"
        quoted_blocks.append(content)
        placeholder_map[placeholder] = content
        return f"\n\n{placeholder}\n\n"
    text = re.sub(r'(\n\n|\t\t|:)“.*?”', extract_quotes, text, flags=re.DOTALL)
    # print([text])

    parts = re.split(r'\n\n|\t\t', text)
    # print((parts))
    paragraphs = []
    for part in parts:
        
        part = part.strip()
        if not part:
            continue
        part = placeholder_map.get(part, part)

        paragraphs.append(part.strip())

    return paragraphs

def split_paragraphs(text):
    """
    Split text into paragraphs and print each one
    """
    normalized = normalize_and_split(text)

    for i, para in enumerate(normalized):
        if para.strip():
            print(para.strip())
            print("-"*50)
        
        
def get_text(node):
    text = node.get("text") + "\n" if node.get("text") else ""
    if node.get("children"):
        for child in node["children"]:
            text += get_text(child) + "\n"
    return text

def extract_chunks(node, metadata, prefix=[]):
    list_chunks = []
    node_num_tokens = node.get("num_tokens", 0)
    text = get_text(node)
    node_num_tokens = counter.count_tokens(text)
    # print(node_num_tokens, "tokens in node", node.get("children") in [None, []])
    prefix.append(node.get("text", ""))
    if node.get("children") in [None, []]:
        if node_num_tokens > 4096:
            parts = text_splitter.split_text(text)
            for part in parts:
                chunk = {
                    "content": part.strip().replace("\r\n", " ")
                }
                if metadata:
                    chunk.update(metadata)
                list_chunks.append(chunk)
            
        else:
            text_chunk = get_text(node)
            chunk = {
                "content": ("\n".join(prefix[:-1]) + "\n" + text_chunk if prefix else text_chunk).strip().replace("\r\n", " ")
            }
            if metadata:
                # print(metadata)
                chunk.update(metadata)
            list_chunks.append(chunk)
    else:
        childrens = node.get("children", [])
        for child in childrens:
            chunks = extract_chunks(child, metadata, prefix)
            for chunk in chunks:
                if counter.count_tokens(chunk['content']) > 4096:
                    parts = text_splitter.split_text(chunk['content'])
                    for part in parts:
                        new_chunk = {
                            "content": part.strip().replace("\r\n", " ")
                        }
                        if metadata:
                            new_chunk.update(metadata)
                        list_chunks.append(new_chunk)
                else:
                    list_chunks.append(chunk)
    prefix.pop()  # remove last element in prefix
    return list_chunks

text = "Trong Thông tư này, các từ ngữ dưới đây được hiểu như sau:1. “Tiền mặt” là các loại tiền giấy, tiền kim loại do Ngân hàng Nhà nước phát hành.\n\n2. “Tiền giấy” bao gồm tiền cotton và tiền polymer do Ngân hàng Nhà nước phát hành.\n\n3. “Tài sản quý” bao gồm vàng, kim khí quý, đá quý, ngoại tệ tiền mặt và các loại tài sản quý khác.\n\n4. “Giấy tờ có giá” bao gồm trái phiếu, tín phiếu và các loại giấy tờ có giá khác theo quy định của pháp luật.\n\n5. “Tờ” là đơn vị về số lượng của tiền giấy, ngoại tệ tiền mặt, giấy tờ có giá.\n\n6. “Miếng” là đơn vị về số lượng của tiền kim loại.\n\n7. “Niêm phong” là việc sử dụng giấy niêm phong và/ hoặc kẹp chì để ghi dấu hiệu trên bó, túi, hộp, bao, thùng tiền đã được đóng gói theo quy định, đảm bảo bó, túi, hộp, bao, thùng tiền được giữ nguyên, đầy đủ.\n\n8. “Kẹp chì” là một phương pháp niêm phong sử dụng kìm chuyên dùng kẹp hai đầu dây đã buộc miệng túi, bao, thùng tiền qua viên chì. Sau khi kẹp, dấu hiệu tên, ký hiệu riêng của đơn vị có tiền phải nổi rõ, đầy đủ trên bề mặt viên chì.\n\n9. “Khách hàng” là cá nhân, tổ chức, doanh nghiệp ngoài ngành Ngân hàng có giao dịch tiền mặt, tài sản quý, giấy tờ có giá với Ngân hàng Nhà nước, tổ chức tín dụng, chi nhánh ngân hàng nước ngoài."
list_chunks = []
tree_construct = TreeConstruct()
batch = 0
# # # print(corpus)
for id,doc in tqdm(enumerate(corpus)):
    list_articles = doc.get("content")
    for article in list_articles:
        if article.get("content_Article") is not None:
            aid = article.get("aid")
            law_id = doc.get("law_id")
            metadata = {
                "aid": aid,
                "law_id": law_id
            }
            content = article.get("content_Article")
            paragraphs = normalize_and_split(content)
            tree_article = tree_construct.construct(
                paragraphs,
            )
            tree_article = tree_construct.update_num_tokens(tree_article)
            tree_article = tree_construct.tree_to_json(tree_article)
            
            list_chunks.extend(extract_chunks(tree_article, metadata))
            
    if id != 0 and id % 500 == 0:
        batch+=1 
        print(len(list_chunks))
        list_chunks_dump = json.dumps(list_chunks, ensure_ascii=False, indent=4)
        with open(f"./leaf_chunks/legal_chunks_{batch}.json", "w") as f:
            # print(list_chunks_dump)
            f.write(list_chunks_dump)
        list_chunks = []
if list_chunks:
    batch+=1 
    print(len(list_chunks))
    list_chunks_dump = json.dumps(list_chunks, ensure_ascii=False, indent=4)
    with open(f"./leaf_chunks/legal_chunks_{batch}.json", "w") as f:
        # print(list_chunks_dump)
        f.write(list_chunks_dump)
    list_chunks = []