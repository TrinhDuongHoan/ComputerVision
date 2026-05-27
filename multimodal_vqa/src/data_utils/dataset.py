import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import json

class VQADataset(Dataset):
    """
    Dataset mẫu cho bài toán VQA.
    Giả định file annotation có định dạng JSON/List of Dicts:
    [
        {"image_path": "img1.jpg", "question": "What is the color of the car?", "answer": "red"},
        ...
    ]
    """
    def __init__(self, annotation_file, img_dir, processor, transform=None):
        self.img_dir = img_dir
        self.processor = processor
        self.transform = transform
        
        with open(annotation_file, 'r') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = os.path.join(self.img_dir, item['image_path'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Lỗi khi mở ảnh {img_path}: {e}")
            # Trả về ảnh đen trắng nhỏ nếu lỗi
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        question = item['question']
        answer = item.get('answer', "") # Có thể rỗng nếu chỉ là tập test
        
        # Dùng processor từ BLIP (hoặc model tương tự)
        encoding = self.processor(image, question, padding="max_length", truncation=True, return_tensors="pt")
        
        # Loại bỏ batch dimension
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        
        # Thêm nhãn nếu có (cho training)
        if answer:
            # Tokenize answer
            labels = self.processor.tokenizer(answer, padding="max_length", truncation=True, return_tensors="pt").input_ids
            labels = labels.squeeze(0)
            # Thay thế padding token id bằng -100 để loss function bỏ qua
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            encoding['labels'] = labels
            
        return encoding

def get_dataloader(annotation_file, img_dir, processor, batch_size=16, shuffle=True, num_workers=4):
    from torch.utils.data import DataLoader
    dataset = VQADataset(annotation_file, img_dir, processor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
