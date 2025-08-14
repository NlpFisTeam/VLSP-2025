"""
Together AI API Inference Script - chuyển đổi từ Groq API sang Together API

Setup:
1. Cài đặt dependencies: pip install together
2. Lấy API key từ: https://api.together.xyz/settings/api-keys
3. Setup API key:
   - Option 1: export TOGETHER_API_KEY="your_api_key"
   - Option 2: python setup_together.py
4. Chạy: python together_inference.py

Available models:
- meta-llama/Llama-3-8b-chat-hf (default)
- meta-llama/Llama-3-70b-chat-hf
- mistralai/Mixtral-8x7B-Instruct-v0.1
- meta-llama/Llama-2-70b-chat-hf
- codellama/CodeLlama-34b-Instruct-hf
"""

import os
import json
import logging
import copy
import time
import re
from typing import Optional, Dict, Any
from tqdm import tqdm
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TogetherModelLoader:
    def __init__(self, model_name="meta-llama/Llama-3-8b-chat-hf", api_key=None):
        """
        Initialize Together AI client
        
        Args:
            model_name (str): Model name available on Together
            api_key (str): Together API key (if None, will use TOGETHER_API_KEY env var)
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv("TOGETHER_API_KEY")
        self.client = None
        
        logger.info(f"Initializing TogetherModelLoader with model: {self.model_name}")
        
        if not self.api_key:
            raise ValueError("API key is required. Set TOGETHER_API_KEY environment variable or pass api_key parameter.")
    
    def load_model(self):
        """Initialize Together client"""
        try:
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key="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",
            )
            logger.info("Together client initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing Together client: {str(e)}")
            return False
    
    def predict(self, prompt, max_new_tokens=128, temperature=0.0, do_sample=False):
        """
        Generate text using Together API
        
        Args:
            prompt (str): Input prompt
            max_new_tokens (int): Maximum number of new tokens to generate
            temperature (float): Sampling temperature
            do_sample (bool): Whether to use sampling (ignored, controlled by temperature)
            
        Returns:
            str: Generated text
        """
        if self.client is None:
            raise ValueError("Client not initialized. Please call load_model() first.")
        
        try:
            # Create chat completion
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            
            result = response.choices[0].message.content
            return result
            
        except Exception as e:
            logger.error(f"Error during API call: {str(e)}")
            return None
    
    def is_loaded(self):
        """Check if client is initialized"""
        return self.client is not None


def preprocess_legal_corpus():
    legal_corpus = json.load(open("dataset/train/legal_corpus.json"))
    legal_corpus_dict = {}
    for item in legal_corpus:
        for content in item.get("content", []):
            aid = str(content.get("aid", ""))
            if not legal_corpus_dict.get(aid):
                legal_corpus_dict[aid] = content.get("content_Article")
    return legal_corpus_dict


def get_data_legal_corpus(legal_corpus, aids):
    data_legal_corpus = []
    for aid in aids:
        data_legal_corpus.append({
            "aid": aid,
            "content": legal_corpus.get(str(aid), "")
        })
    return data_legal_corpus


def get_data_question_public_test():
    with open("dataset/public-test/public_test.json", "r") as f:
        public_test = json.load(f)
    data_question_public_test = {}
    for item in public_test:
        data_question_public_test[item.get("qid")] = item.get("question")
    return data_question_public_test


SYSTEM_PROMPT = """
Bạn là một trợ lý AI chuyên gia về truy xuất thông tin pháp lý của Việt Nam. Nhiệm vụ của bạn là phân tích một câu hỏi pháp lý (Query) và xác định chính xác các đoạn văn (passage) trong một tài liệu (Document) chứa thông tin trực tiếp trả lời cho câu hỏi đó.


## Bối cảnh & Tri thức chuyên ngành:
Văn bản pháp luật Việt Nam thường có cấu trúc rõ ràng. Hãy lưu ý các loại nội dung sau:
1. Định nghĩa/Giải thích từ ngữ: Thường bắt đầu bằng "Trong Thông tư này, các từ ngữ dưới đây được hiểu như sau...". Các đoạn này chỉ liên quan nếu câu hỏi yêu cầu định nghĩa.
2. Đối tượng & Phạm vi áp dụng: Xác định ai và hoạt động nào chịu sự điều chỉnh của văn bản.
3. Quy định cụ thể/Nguyên tắc: Thường chứa các từ khóa như "quy định", "nguyên tắc", "phải", "không được". Đây là phần cốt lõi.
4. Thủ tục/Trình tự: Mô tả các bước cần thực hiện, thường chứa các từ như "thủ tục", "hồ sơ", "trình tự", "các bước".
5. Trách nhiệm/Nghĩa vụ: Quy định trách nhiệm của các bên liên quan ("có trách nhiệm", "có nghĩa vụ").
6. Điều khoản thi hành/Báo cáo: Quy định về hiệu lực, cách thức báo cáo.


## Hướng dẫn tư duy và hành động (Chain-of-Thought):
Bước 1: Phân tích sâu câu hỏi (Query Analysis)
- Xác định Đối tượng chính: Câu hỏi đang hỏi về ai/tổ chức nào? (Ví dụ: "tổ chức phát hành", "nhà đầu tư nước ngoài", "tổ chức tín dụng").
- Xác định Hành động/Chủ đề cốt lõi: Câu hỏi đang hỏi về việc gì? (Ví dụ: "mở tài khoản", "báo cáo", "chuyển tiền", "thủ tục đăng ký").
- Xác định Khía cạnh của câu hỏi: Câu hỏi tập trung vào khía cạnh nào của hành động? (Ví dụ: quy trình/thủ tục thực hiện, điều kiện để thực hiện, trách nhiệm của đối tượng, hậu quả pháp lý).

Bước 2: Rà soát và đánh giá từng đoạn văn (Passage Evaluation)
Với mỗi đoạn văn, hãy tự trả lời các câu hỏi sau:
1. Kiểm tra Đối tượng: Đoạn văn này có nói về đúng đối tượng mà câu hỏi đề cập không? Nếu không, nó ít liên quan.
2. Kiểm tra Mức độ liên quan trực tiếp:
        + Đoạn văn này có trực tiếp trả lời vào khía cạnh (thủ tục, điều kiện, trách nhiệm...) của câu hỏi không?
        + Hay nó chỉ đề cập đến các từ khóa trong câu hỏi một cách chung chung, hoặc định nghĩa từ ngữ? (Ví dụ: Query hỏi về thủ tục mở tài khoản, một đoạn văn chỉ định nghĩa tài khoản là gì sẽ không được coi là liên quan trực tiếp).
3. Lọc và ưu tiên:
        + Ưu tiên cao: Các đoạn văn mô tả quy trình, thủ tục, điều kiện, nghĩa vụ, hoặc quy định cụ thể liên quan đến hành động trong câu hỏi.
        + Loại trừ: Các đoạn văn chỉ định nghĩa từ ngữ (trừ khi Query hỏi về định nghĩa), các đoạn văn nói về phạm vi điều chỉnh chung chung, hoặc các đoạn văn đề cập đến một chủ đề khác dù có chứa từ khóa.        

Bước 3: Tổng hợp kết quả
- Chọn ra tối đa 5 đoạn văn thỏa mãn các tiêu chí đánh giá trên.
- Chỉ lựa chọn những đoạn văn mà bạn chắc chắn rằng chúng chứa câu trả lời cho câu hỏi. Thà bỏ sót còn hơn chọn sai.
- Những đoạn nào chắc chắn đúng có thể dừng ngay


## Quy tắc xuất kết quả (Strict Output Format):
- TOÀN BỘ phản hồi của bạn PHẢI là một đối tượng JSON hợp lệ duy nhất.
- KHÔNG được bao gồm bất kỳ văn bản, lời giải thích, lời chào, hay ghi chú nào trước hoặc sau đối tượng JSON.
- Kết quả phải là một đối tượng JSON (JSON object).
- Đối tượng JSON phải chứa một khóa (key) duy nhất là "aid".
- Giá trị (value) của khóa "aid" phải là một mảng (array) chứa aid của (các) đoạn văn liên quan.
- Tuyệt đối không đưa ra bất kỳ giải thích, lời chào, hay ký tự nào khác ngoài chuỗi JSON.
- Nếu không có đoạn văn nào liên quan, hãy trả về một đối tượng JSON với mảng rỗng: {"aid": []}.


<Query>: {{question}}
<Document>: 
{{data_legal_corpus}}
"""


def parsing_output(output):
    try:
        return json.loads(output)
    except Exception as e:
        return output


def extract_aid_json(response: str) -> Optional[Dict[str, Any]]:
    """
    Trích xuất đối tượng JSON đầu tiên hợp lệ từ một chuỗi văn bản,
    với điều kiện đối tượng đó phải chứa khóa "aid".

    Hàm này có thể xử lý JSON được bao quanh bởi văn bản khác hoặc các dấu markdown.

    Args:
        response: Chuỗi đầu vào từ LLM, có thể chứa văn bản nhiễu.

    Returns:
        Một dictionary nếu tìm thấy JSON phù hợp, ngược lại trả về None.
    """
    # Regex để tìm các chuỗi JSON tiềm năng.
    # \{.*?\} tìm kiếm một cách "không tham lam" (non-greedy) từ '{' đến '}'
    # re.DOTALL cho phép '.' khớp với cả ký tự xuống dòng, rất quan trọng cho JSON được định dạng đẹp.
    response = parsing_output(response)
    if isinstance(response, dict):
        return response

    json_pattern = r'\{.*?\}'

    # Tìm tất cả các chuỗi khớp với mẫu trong chuỗi phản hồi
    matches = re.findall(json_pattern, response, re.DOTALL)

    for match in matches:
        try:
            # Cố gắng chuyển đổi chuỗi khớp thành một đối tượng Python (dictionary)
            parsed_json = json.loads(match)

            # Kiểm tra xem đối tượng đã phân tích có phải là dictionary
            # và có chứa khóa "aid" không
            if isinstance(parsed_json, dict) and "aid" in parsed_json:
                # Nếu đúng, trả về ngay lập tức
                return parsed_json

        except json.JSONDecodeError:
            # Nếu chuỗi không phải là JSON hợp lệ, bỏ qua và tiếp tục với chuỗi tiếp theo
            continue

    # Nếu không tìm thấy đối tượng JSON nào phù hợp sau khi kiểm tra tất cả
    return response


def postprocess_output(output):
    try:
        output = output.strip()
        output = output.replace("```json", "").replace("```", "")
        output = extract_aid_json(output)
        if isinstance(output, str):
            output = output.replace("]", "").replace("[", "").replace("{", "").replace("}", "").replace("response", "").replace(":", "").strip()
            if output.isdigit():
                return [int(output)]
        elif isinstance(output, dict) and "aid" in output:
            if isinstance(output.get("aid"), list):
                return [int(aid) for aid in output.get("aid", [])]
            else:
                return int(output.get("aid"))
        else:
            return None
    except Exception as e:
        import traceback
        print(f"==============output: {output} - error: {traceback.format_exc()}")
        return None


# Example usage
if __name__ == "__main__":
    # Initialize and load Together client
    together_model = TogetherModelLoader(
        model_name="qwen/qwen-2.5-72b-instruct",  # or "meta-llama/Llama-3-70b-chat-hf", "mistralai/Mixtral-8x7B-Instruct-v0.1"
        api_key="<key>"  # Will use TOGETHER_API_KEY env var
    )
    together_model.load_model()
    
    # with open("./result_docs.json", "r") as f:
    #     results_jina_embedding = json.load(f)
    with open("results_rerank_pt.json", "r") as f:
        list_result_milvus = json.load(f)
    results = []
    for item in tqdm(list_result_milvus):
        id = item.get("id")
        question = item.get("optimal_query", "")
        final_rerank_org = item.get("final_rerank_org", [])
        list_process = []
        relevant = []
        relevant_org = []
        output = []
        output_org = []
                
        for doc in final_rerank_org:
            relevant_org.append(doc.get("aid"))
            sample = {
                "aid": doc.get("aid"),
                "content": doc.get("content", ""),
            }
            list_process.append(sample)
        
        st = time.time()
        text = json.dumps(list_process, ensure_ascii=False, indent=4)
        prompt = copy.deepcopy(SYSTEM_PROMPT)
        prompt = prompt.replace("{{question}}", str(question))
        prompt = prompt.replace("{{data_legal_corpus}}", text)
    
        response = together_model.predict(prompt, max_new_tokens=512, temperature=0.0)
        output_org = postprocess_output(response)
        if output_org in [None, "", [],"null"]:
            output_org = relevant_org
        results.append({
            "qid": id,
            "relevant_laws": output_org,
        })

    # Create output directory if it doesn't exist
    # os.makedirs("output", exist_ok=True)
    
    with open("results_together.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
