from pydantic import BaseModel
from typing import Optional, Union

class TreeNode:
    id: int
    text: str
    level: int
    pattern: str
    enum_pattern: Optional[Union[str, int]]
    parent_id: int
    type_node: str
    children: list
    num_tokens: int
    def __init__(
        self, 
        id: int = 0, 
        text: str = "", 
        level: int = 100, 
        pattern: str = "", 
        enum_pattern: Optional[Union[str, int]] = None,
        children: list = [],
        type_node: str = "content",
        num_tokens: int = 0
    ):
        self.id = id
        self.text = text
        self.level = level
        self.pattern = pattern
        self.enum_pattern = enum_pattern
        self.children = children
        self.type_node = type_node
        self.num_tokens = num_tokens
    # is_leaf: bool
    

    def compare_enum_pattern(self, enum1, enum2):
        
        return False