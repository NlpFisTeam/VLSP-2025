from DocumentTreeConstruct.base.tree_construct import TreeConstruct

tree_construct = TreeConstruct()
print(tree_construct.extract_enum_pattern("Phụ Lục A:"))
elements = []
f = open("/home/aird/hoailb3/modules/offical_lib/document_lib/tree_construct/example/text.txt")
for line in f:
    elements.append(line.strip())
f.close()

root = tree_construct.construct(
    elements
)
import json
print(json.dumps(tree_construct.tree_to_json(root), ensure_ascii=False, indent = 4))

# print(tree_construct.check_header("II: "))

