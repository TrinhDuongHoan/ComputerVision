# Multimodal Visual Question Answering (VQA)

Dự án này sử dụng mô hình [BLIP (Bootstrapping Language-Image Pre-training)](https://huggingface.co/Salesforce/blip-vqa-base) từ HuggingFace để trả lời các câu hỏi về hình ảnh (Multimodal VQA).

## Cấu trúc thư mục

```text
multimodal_vqa/
├── data/                   # Thư mục chứa dữ liệu ảnh và annotations
├── notebooks/              # Jupyter notebooks dùng để thử nghiệm (nếu cần)
├── requirements.txt        # Các thư viện Python cần thiết
├── src/                    # Source code chính
│   ├── data_utils/         # Chứa code xử lý dataset (PyTorch DataLoader)
│   │   ├── __init__.py
│   │   └── dataset.py      # Code load ảnh và xử lý json annotation
│   ├── models/             # Chứa kiến trúc và wrapper của models
│   │   ├── __init__.py
│   │   └── vqa_model.py    # Wrapper class cho BLIP model
│   ├── inference.py        # Script để chạy predict trực tiếp (CLI)
│   └── train.py            # Skeleton script dùng để fine-tune model
└── README.md
```

## Cài đặt

1. Tạo môi trường ảo (khuyên dùng):
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Cài đặt các thư viện:
```bash
pip install -r requirements.txt
```

## Cách sử dụng (Inference)

Bạn có thể test trực tiếp một hình ảnh (từ local hoặc URL) thông qua CLI:

**Dùng ảnh URL:**
```bash
python src/inference.py --image "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg" --question "how many dogs are in the picture?"
```

**Dùng ảnh Local:**
```bash
python src/inference.py --image "data/my_image.jpg" --question "what color is the sky?"
```

## Hướng dẫn Fine-tuning (Training)

Nếu bạn muốn train/fine-tune model trên dữ liệu riêng, hãy chuẩn bị 1 file JSON format như sau:
```json
[
    {"image_path": "img1.jpg", "question": "What is the color of the car?", "answer": "red"},
    {"image_path": "img2.jpg", "question": "How many people?", "answer": "2"}
]
```

Sau đó chạy script train:
```bash
python src/train.py --data_json path/to/annotations.json --img_dir path/to/images --epochs 3 --batch_size 4
```

## Tùy biến Model
Mặc định dự án dùng `Salesforce/blip-vqa-base`. Bạn có thể thay đổi trong `inference.py` hoặc truyền param vào hàm khởi tạo của `BLIPVQA`.
