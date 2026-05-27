import argparse
from PIL import Image
import requests
from io import BytesIO
from models.vqa_model import BLIPVQA

def load_image(image_path_or_url):
    """Load ảnh từ đường dẫn local hoặc URL."""
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith("https://"):
        response = requests.get(image_path_or_url)
        img = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        img = Image.open(image_path_or_url).convert('RGB')
    return img

def main():
    parser = argparse.ArgumentParser(description="Multimodal VQA Inference using BLIP")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn đến file ảnh hoặc URL")
    parser.add_argument("--question", type=str, required=True, help="Câu hỏi về bức ảnh")
    parser.add_argument("--model", type=str, default="Salesforce/blip-vqa-base", help="Tên model trên HuggingFace")
    
    args = parser.parse_args()

    print(f"[*] Loading Image from: {args.image}")
    try:
        image = load_image(args.image)
    except Exception as e:
        print(f"[!] Lỗi khi load ảnh: {e}")
        return

    print(f"[*] Question: '{args.question}'")
    
    # Khởi tạo model
    vqa_model = BLIPVQA(model_name=args.model)
    
    # Dự đoán
    print("[*] Predicting...")
    answer = vqa_model.predict([image], [args.question])
    
    print("-" * 50)
    print(f"Answer: {answer[0]}")
    print("-" * 50)

if __name__ == "__main__":
    main()
