import tiktoken

class TokenCounter:
    def __init__(self, model_name="gpt-4"):
        self.encoding = tiktoken.encoding_for_model(model_name)
    
    def count_tokens(self, text):
        tokens = self.encoding.encode(text)
        return len(tokens)
    
    def calculate_tokens_recursive(self, node):
        if 'children' not in node or not node['children']:
            node['num_tokens'] = self.count_tokens(node.get('content', ''))
            return node
        
        total_tokens = 0
        for child in node['children']:
            child_node = self.calculate_tokens_recursive(child)
            total_tokens += child_node['num_tokens']
        
        node['num_tokens'] = total_tokens + self.count_tokens(node.get('content', ''))
        return node

if __name__ == "__main__":
    # Example usage
    text = "1. Bổ sung điểm l Khoản 1 Điều 2 như sau:“\t\tl) Thân nhân thành viên cơ quan đại diện nước ngoài tại Việt Nam được phép làm việc tại Việt Nam theo quy định tại điều ước quốc tế mà nước Cộng hòa xã hội chủ nghĩa Việt Nam làm thành viên.”2. Sửa đổi Điều 4 như sau:“Điều 4. Sử dụng người lao động nước ngoài1. Xác định nhu cầu sử dụng người lao động nước ngoài\t\ta) Người sử dụng lao động (trừ nhà thầu) có trách nhiệm xác định nhu cầu sử dụng người lao động nước ngoài đối với từng vị trí công việc mà người lao động Việt Nam chưa đáp ứng được và báo cáo giải trình với Ủy ban nhân dân tỉnh, thành phố trực thuộc Trung ương (sau đây viết tắt là Ủy ban nhân dân cấp tỉnh) nơi người lao động nước ngoài dự kiến làm việc. Trong quá trình thực hiện nếu thay đổi nhu cầu sử dụng người lao động nước ngoài thì người sử dụng lao động phải báo cáo Ủy ban nhân dân cấp tỉnh;\t\tb) Trường hợp người lao động nước ngoài quy định tại các Khoản 3, 4, 5 và 8 Điều 172 Bộ luật lao động và điểm e, điểm h, điểm i Khoản 2 Điều 7 Nghị định này thì người sử dụng lao động không phải thực hiện xác định nhu cầu sử dụng người lao động nước ngoài.\n\n2. Ủy ban nhân dân cấp tỉnh có văn bản chấp thuận cho người sử dụng lao động về việc sử dụng người lao động nước ngoài đối với từng vị trí công việc.”3. Sửa đổi, bổ sung điểm i Khoản 2 Điều 7 như sau:“\t\ti) Thân nhân thành viên cơ quan đại diện nước ngoài tại Việt Nam không thuộc diện cấp giấy phép lao động theo quy định tại điều ước quốc tế mà nước Cộng hòa xã hội chủ nghĩa Việt Nam làm thành viên;”4. Bổ sung điểm m Khoản 2 Điều 7 như sau:“\t\tm) Người chịu trách nhiệm thành lập hiện diện thương mại”5. Sửa đổi, bổ sung Khoản 2 Điều 8 như sau:“2. Người sử dụng lao động đề nghị Sở Lao động - Thương binh và Xã hội nơi người nước ngoài dự kiến làm việc xác nhận người lao động nước ngoài không thuộc diện cấp giấy phép lao động trước ít nhất 07 ngày làm việc, kể từ ngày người lao động nước ngoài bắt đầu làm việc, trừ các trường hợp quy định tại Khoản 4, Khoản 5 Điều 172 của Bộ luật lao động và điểm e, điểm i Khoản 2 Điều 7 Nghị định này thì không phải làm thủ tục xác nhận người lao động nước ngoài không thuộc diện cấp giấy phép lao động.”6. Sửa đổi, bổ sung Khoản 6 Điều 10 như sau:“6. Bản sao hộ chiếu hoặc giấy tờ có giá trị thay hộ chiếu hoặc giấy tờ có giá trị đi lại quốc tế còn giá trị theo quy định của pháp luật.”7. Sửa đổi, bổ sung Khoản 2 Điều 12 như sau:“2. Trong thời hạn 05 ngày làm việc, kể từ ngày nhận đủ hồ sơ đề nghị cấp giấy phép lao động, Sở Lao động - Thương binh và Xã hội cấp giấy phép lao động cho người lao động nước ngoài theo mẫu do Bộ Lao động - Thương binh và Xã hội quy định và phát hành thống nhất. Trường hợp không cấp giấy phép lao động thì có văn bản trả lời và nêu rõ lý do.”8. Sửa đổi, bổ sung điểm b Khoản 1 Điều 20 như sau:“\t\tb) Thực hiện chấp thuận nhu cầu sử dụng người lao động nước ngoài; xác nhận không thuộc diện cấp giấy phép lao động; cấp, cấp lại giấy phép lao động và đề nghị cơ quan công an trục xuất người lao động nước ngoài làm việc tại Việt Nam không có giấy phép lao động đối với người lao động nước ngoài làm việc cho người sử dụng lao động quy định tại các điểm d, đ, e, g, l Khoản 2 Điều 2 Nghị định này và người sử dụng lao động quy định tại điểm a Khoản 2 Điều 2 có trụ sở chính tại một tỉnh, thành phố nhưng có văn phòng đại diện và chi nhánh tại các tỉnh, thành phố khác thì được lựa chọn thực hiện tại Bộ Lao động - Thương binh và Xã hội.”"
    counter = TokenCounter()
    num_tokens = counter.count_tokens(text)
    print(f"Number of tokens in the text: {num_tokens}")
