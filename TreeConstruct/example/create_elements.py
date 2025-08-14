from DocReader.reader.base.WordReader import (
    WordReader
)
from DocReader.reader.base.PDFReader import (
    PDFReader
)
from pathlib import Path
import json
from DocumentTreeConstruct.base.tree_construct import TreeConstruct
word_reader = WordReader()
pdf_reader = PDFReader()

# document = word_reader.extract_text_elements(
#     file_path=Path("/home/aird/hoailb3/modules/doc_process_modules/files/28qdns15_ChinhSachHoTroVayTienVaLaiVayMuaNhaMuaXeOToChoCanBoCongNghe (1).docx"),
# )

document = pdf_reader.parse(
    file_path=Path("/home/aird/hoailb3/modules/doc_process_modules/files/20220303_true_platform_esop_plan.pdf"),
    doc_id=1,
)


# print(document)
print(document.tree_structure)

# for text_element in document:
#     print(text_element)
#     print("-"*100)

# tree_construct = TreeConstruct()

# root_node = tree_construct.construct(document)
# json_tree = tree_construct.tree_to_json(root_node)
# print(json_tree)

# # # print(list_node)
# for node in list_node:
#     print(f"id: {node.id}")
#     print(f"text: {node.text}")
#     print(f"level: {node.level}")
#     print(f"pattern: {node.pattern}")
#     print(f"children: {node.children}")
#     print(f"number of children: {len(node.children)}")
#     print("-"*100)
