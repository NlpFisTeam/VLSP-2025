import re
import json
from DocumentTreeConstruct.base.model.tree_node import TreeNode
from DocumentTreeConstruct.base.token_counter import TokenCounter
import unicodedata
class TreeConstruct:
    def __init__(self):
        self.header_regex = [
            r"^(Chương|Chapter|Phần|Section|Mục|Phụ Lục|CHƯƠNG|CHAPTER|SECTION|APPENDIX|PHỤ LỤC)\s+([IVX]+|(\d+)|[IVX]+[\.\)]|(\d+[\.\):]))",
            r"^(Phụ Lục|Appendix|PHỤ LỤC|APPENDIX)\s+([IVX]+|[A-ZÀ-Ỹ]|(\d+)|[IVX]+[\.\)]|(\d+[\.\):]))",
            r"^(Điều|Article|ĐIỀU|ARTICLE|Điều)\s+([IVX]+|(\d+)|[IVX]+[\.\):]|(\d+[\.\):]))",
            r"^(Khoản|Clause|Term|KHOẢN|CLAUSE|TERM)\s+([IVX]+|(\d+)|[IVX]+[\.\):]|(\d+[\.\):]))",
            r"^(Điểm|Point|ĐIỂM|POINT)\s+([IVX]+|(\d+)|[IVX]+[\.\):]|(\d+[\.\):]))",
            r"^(Bước|Step|BƯỚC|STEP)\s+(\d+[\.\):])",
            r"^[IVX]+[\.\):]",
            r"^\([ivx]+[\.\):]",
            r"^[A-ZÀ-Ỹ][.)-:]",
            r"^\d+[.)-]",
            r"^\(\d+[.)-:]",
            r"^\d+\.\d+[.)-:]?",
            r"^\d+\.\d+\.\d+[.)-:]?",
            r"^[a-zà-ỹ]+[.)-:]",
            r"^[(][a-zà-ỹ]+[.)-:]",
            r"^[a-zà-ỹ]+\.\d+[.)-:]",
            r"^[a-zà-ỹ]+\.\d+\.\d+[.)-:]",
            # r"^[A-Z\s]+$",

        ]
        self.token_counter = TokenCounter()
        self.vn_alphabet = "aăâbcdđeêghiklmnoôơpqrstuưvwxyzAĂÂBCDĐEÊGHIKLMNOÔƠPQRSTUƯVWXYZ"
        self.vn_order = {char: i for i, char in enumerate(self.vn_alphabet)}

    def normalize_vietnamese(self,text):
        text = unicodedata.normalize('NFC', text)
        return text

    def extract_enum_pattern(
        self,
        text
    ):
        text = self.normalize_vietnamese(text)
        # Ưu tiên bắt đầu bằng số thập phân như 3.3 hoặc 3.3.1
        decimal_match = re.match(r"^(\d+\.\d+(?:\.\d+)?)", text)
        if decimal_match:
            return decimal_match.group(1)
        for pattern in self.header_regex:
            pattern = self.normalize_vietnamese(pattern)
            match = re.search(pattern, text)
            if match:
                for group in reversed(match.groups() or []):
                    if group:
                        return re.sub(r"[^\w\.]+$", "", group)
                return re.sub(r"[^a-zà-ỹA-ZÀ-Ỹ0-9\.]+", "", match.group())
        return None

    def check_header(
        self, 
        text: str
    ):
        for pattern in reversed(self.header_regex):
            # print(text, pattern)
            pattern = self.normalize_vietnamese(pattern)
            matches = re.search(pattern, text)
            if matches:
                return pattern
        return None
    
    def find_parent_node(
        self,
        stack: list,
        current_pattern: str
    ):
        # print(stack)
        for node in reversed(stack):
            if node and node.pattern != current_pattern:
                return node
        return None

    def check_roman_numeral(
        self,
        text: str
    ):
        roman_numeral_pattern = r"^(?=[IVXLCDM])([IVXLCDM]+)$"
        match = re.match(roman_numeral_pattern, text.strip(), re.IGNORECASE)
        if match:
            # Check if the matched Roman numeral is valid
            roman_numeral = match.group(1)
            if all(char in "IVXLCDM" for char in roman_numeral):
                return roman_numeral
        return None
    
    def roman_to_int(self, roman):
        roman_values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
        total = 0
        prev_value = 0
        for char in reversed(roman.upper()):
            value = roman_values.get(char, 0)
            if value < prev_value:
                total -= value
            else:
                total += value
            prev_value = value
        return total
    
    def compare_enum_patterns(
        self,
        enum1: str,
        enum2: str
    ):
        # 0 mean enum1 < enum2
        # 1 mean enum1 > enum2
        # -1 mean enum1 == enum2
        
        if not enum1 or not enum2:
            return -1 if enum1 == enum2 else (0 if not enum1 else 1)
        
        # Normalize input
        enum1 = self.normalize_vietnamese(enum1)
        enum2 = self.normalize_vietnamese(enum2)
        
        if enum1 == enum2:
            return -1
        
        is_roman1 = self.check_roman_numeral(enum1)
        is_roman2 = self.check_roman_numeral(enum2)
        
        if is_roman1 and is_roman2:
            val1 = self.roman_to_int(is_roman1)
            val2 = self.roman_to_int(is_roman2)
            if val1 < val2:
                return 0
            elif val1 > val2:
                return 1
            else:
                return -1
                
        elif is_roman1 or is_roman2:
            return 0 if is_roman1 else 1
        
        # Xử lý pattern chữ.số (a.3, a.12, etc.)
        letter_num_pattern = r"^([a-zà-ỹA-ZÀ-Ỹ]+)\.(\d+)$"
        match1 = re.match(letter_num_pattern, enum1)
        match2 = re.match(letter_num_pattern, enum2)
        
        if match1 and match2:
            letter1, num1 = match1.groups()
            letter2, num2 = match2.groups()
            
            # So sánh phần chữ trước
            if letter1 != letter2:
                if self.vn_order.get(letter1) and self.vn_order.get(letter2):
                    return 0 if self.vn_order[letter1] < self.vn_order[letter2] else 1
                return 0 if letter1 < letter2 else 1
            
            # Nếu phần chữ giống nhau, so sánh phần số
            int_num1, int_num2 = int(num1), int(num2)
            if int_num1 < int_num2:
                return 0
            elif int_num1 > int_num2:
                return 1
            else:
                return -1
        
        # Check if one matches letter-number pattern and other matches decimal pattern
        # Handle cases like "a.1" vs "a.1.1"
        letter_num_match1 = re.match(r"^([a-zà-ỹA-ZÀ-Ỹ]+)\.(\d+)$", enum1)
        decimal_match1 = re.match(r"^([a-zà-ỹA-ZÀ-Ỹ]+)\.(\d+(?:\.\d+)+)$", enum1)
        letter_num_match2 = re.match(r"^([a-zà-ỹA-ZÀ-Ỹ]+)\.(\d+)$", enum2)
        decimal_match2 = re.match(r"^([a-zà-ỹA-ZÀ-Ỹ]+)\.(\d+(?:\.\d+)+)$", enum2)
        
        if (letter_num_match1 and decimal_match2) or (decimal_match1 and letter_num_match2):
            # Extract base parts for comparison
            if letter_num_match1:
                base1 = letter_num_match1.group(1)
                num_part1 = letter_num_match1.group(2)
            else:
                base1 = decimal_match1.group(1)
                num_part1 = decimal_match1.group(2)
                
            if letter_num_match2:
                base2 = letter_num_match2.group(1)
                num_part2 = letter_num_match2.group(2)
            else:
                base2 = decimal_match2.group(1)
                num_part2 = decimal_match2.group(2)
            
            # If bases are the same, compare using decimal logic
            if base1 == base2:
                parts1 = [int(x) for x in num_part1.split('.')]
                parts2 = [int(x) for x in num_part2.split('.')]
                
                min_len = min(len(parts1), len(parts2))
                for i in range(min_len):
                    if parts1[i] < parts2[i]:
                        return 0
                    elif parts1[i] > parts2[i]:
                        return 1
                
                # Shorter version is greater (a.1 > a.1.1)
                if len(parts1) < len(parts2):
                    return 1
                elif len(parts1) > len(parts2):
                    return 0
                else:
                    return -1
        
        # Xử lý pattern số thập phân (3.3, 3.11, etc.)
        if '.' in enum1 and '.' in enum2:
            if enum1.replace('.', '').isdigit() and enum2.replace('.', '').isdigit():
                try:
                    parts1 = [int(x) for x in enum1.split('.')]
                    parts2 = [int(x) for x in enum2.split('.')]
                    
                    # So sánh từng phần
                    min_len = min(len(parts1), len(parts2))
                    for i in range(min_len):
                        if parts1[i] < parts2[i]:
                            return 0
                        elif parts1[i] > parts2[i]:
                            return 1
                    
                    # Shorter version is greater (1.2 > 1.2.3)
                    if len(parts1) < len(parts2):
                        return 1
                    elif len(parts1) > len(parts2):
                        return 0
                    else:
                        return -1
                except ValueError:
                    pass
        
        # Xử lý Vietnamese alphabet đơn lẻ
        if (len(enum1) == 1 and len(enum2) == 1 and 
            self.vn_order.get(enum1) and self.vn_order.get(enum2)):
            if self.vn_order[enum1] < self.vn_order[enum2]:
                return 0
            elif self.vn_order[enum1] > self.vn_order[enum2]:
                return 1
            else:
                return -1
        
        # Xử lý số nguyên
        if enum1.isdigit() and enum2.isdigit():
            int1, int2 = int(enum1), int(enum2)
            if int1 < int2:
                return 0
            elif int1 > int2:
                return 1
            else:
                return -1
        
        # Xử lý trường hợp mixed: chữ vs số
        if enum1.isdigit() and not enum2.isdigit():
            return 0  # Số đứng trước chữ
        elif not enum1.isdigit() and enum2.isdigit():
            return 1  # Chữ đứng sau số
        
        # Fallback: so sánh lexicographic
        if enum1 < enum2:
            return 0
        elif enum1 > enum2:
            return 1
        else:
            return -1     
    
    def count_tokens(
        self,
        text: str
    ):
        return self.token_counter.count_tokens(text)
    
    def construct(
        self,
        text_elements : list
    ):
        stack = []
        level_id = 1
        root = TreeNode(
            id=-1,
            text="",
            level=1,
            pattern="",
            children=[],
            num_tokens=0
        )
        stack.append(root)
        total_num_tokens = 0
        for index, text in enumerate(text_elements):
            text = self.normalize_vietnamese(text)
            num_tokens = self.count_tokens(text)
            header_pattern =  self.check_header(text)
            enum_pattern = self.extract_enum_pattern(text)
            # print("header_pattern", header_pattern, stack)
            if stack == []:
                # print(stack)
                if header_pattern:
                    node = TreeNode(
                        id=index,
                        text=text,
                        level=level_id,
                        pattern=header_pattern,
                        children=[],
                        num_tokens=num_tokens,
                        enum_pattern=enum_pattern
                    )
                    root.children.append(node)
                    # root.num_tokens += node.num_tokens
                    stack.append(node)
                else:
                    # print(level_id)
                    node = TreeNode(
                        id=index,
                        text=text,
                        level=level_id,
                        pattern="",
                        children=[],
                        num_tokens=num_tokens,
                        enum_pattern=enum_pattern
                    )
                    root.children.append(node)
                    # print([node.text], node.level)
                    # root.num_tokens += node.num_tokens
                    # total_num_tokens += node.num_tokens
            else:
                add_node = False
                if header_pattern:
                    for node_index,node in enumerate(reversed(stack)):
                        if node.pattern == header_pattern :
                            compare_result = self.compare_enum_patterns(node.enum_pattern, enum_pattern)
                            parent_finding = False
                            if compare_result == 0:
                                parent_finding = True             
                            if parent_finding:
                                stack = stack[:len(stack)-node_index-1]
                                parent_node = self.find_parent_node(stack, header_pattern)
                                node_new = TreeNode(
                                    id=index,
                                    text=text,
                                    level=parent_node.level + 1 if parent_node else node.level,
                                    pattern=header_pattern,
                                    children=[],
                                    num_tokens=num_tokens,
                                    enum_pattern=enum_pattern
                                )
                                if parent_node:
                                    parent_node.children.append(node_new)
                                    # parent_node.num_tokens += node_new.num_tokens
                                # root.num_tokens += node_new.num_tokens
                                stack.append(node_new)

                                add_node = True 
                                break                    
                            
                    if not add_node:
                        node_new = TreeNode(
                            id=index,
                            text=text,
                            level=len(stack)+1,
                            pattern=header_pattern,
                            children=[],
                            num_tokens=num_tokens,
                            enum_pattern=enum_pattern
                        )
                        if stack:
                            stack[-1].children.append(node_new)
                            # stack[-1].num_tokens += node_new.num_tokens
                        # root.num_tokens += node_new.num_tokens     
                        stack.append(node_new)
                else:

                    node_new = TreeNode(
                        id=index,
                        text=text,
                        level=len(stack)+1,
                        pattern="",
                        children=[],
                        num_tokens=num_tokens,
                        enum_pattern=enum_pattern
                    )
                    if stack:
                        stack[-1].children.append(node_new)
                        # stack[-1].num_tokens += node_new.num_tokens
                    # root.num_tokens += node_new.num_tokens
        return root

    def update_num_tokens(
        self,
        root_node: TreeNode
    ):
        if root_node.children:
            for child in root_node.children:
                self.update_num_tokens(child)
            root_node.num_tokens += sum(child.num_tokens for child in root_node.children)
        return root_node
    
    def tree_to_json(
        self,
        root_node: TreeNode
    ) -> str:
        if root_node:
            return json.loads(json.dumps(root_node, default=lambda o: o.__dict__, indent=4, ensure_ascii=False))
        else:           
            return None

    
if __name__ == "__main__":
    tree_construct = TreeConstruct()
    print(tree_construct.check_header("Chương 1"))