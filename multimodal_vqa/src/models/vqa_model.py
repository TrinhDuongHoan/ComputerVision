import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForQuestionAnswering

class BLIPVQA(nn.Module):
    """
    Wrapper cho mô hình BLIP VQA từ Hugging Face.
    """
    def __init__(self, model_name="Salesforce/blip-vqa-base", device=None):
        super(BLIPVQA, self).__init__()
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {model_name} on {self.device}...")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForQuestionAnswering.from_pretrained(model_name).to(self.device)

    def forward(self, images, questions):
        """
        Inference / Training Forward pass.
        Trong chế độ training, transformers model trả về loss nếu truyền labels.
        Ở đây ta chủ yếu dùng cho inference.
        """
        inputs = self.processor(images, questions, return_tensors="pt", padding=True).to(self.device)
        return self.model(**inputs)

    def predict(self, images, questions):
        """
        Hàm dự đoán câu trả lời.
        images: list of PIL Images hoặc single PIL Image
        questions: list of strings hoặc single string
        """
        inputs = self.processor(images, questions, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs)
        
        answers = self.processor.batch_decode(out, skip_special_tokens=True)
        return answers
