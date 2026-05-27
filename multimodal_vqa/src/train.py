import argparse
import torch
from torch.optim import AdamW
from tqdm import tqdm
from models.vqa_model import BLIPVQA
from data_utils.dataset import get_dataloader

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        pixel_values = batch['pixel_values'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device) if 'labels' in batch else None
        
        optimizer.zero_grad()
        
        # BLIP model input
        outputs = model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    return total_loss / len(dataloader)

def main():
    parser = argparse.ArgumentParser(description="Fine-tune VQA Model")
    parser.add_argument("--data_json", type=str, required=True, help="Đường dẫn đến file JSON chứa annotations")
    parser.add_argument("--img_dir", type=str, required=True, help="Thư mục chứa ảnh")
    parser.add_argument("--epochs", type=int, default=3, help="Số epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    
    args = parser.parse_args()

    # Khởi tạo Model
    vqa_model = BLIPVQA()
    device = vqa_model.device
    
    # DataLoader
    print("[*] Preparing data...")
    dataloader = get_dataloader(
        args.data_json, 
        args.img_dir, 
        processor=vqa_model.processor, 
        batch_size=args.batch_size
    )
    
    # Optimizer
    optimizer = AdamW(vqa_model.model.parameters(), lr=args.lr)
    
    print("[*] Starting Training...")
    for epoch in range(args.epochs):
        avg_loss = train_epoch(vqa_model, dataloader, optimizer, device)
        print(f"Epoch {epoch+1}/{args.epochs} - Average Loss: {avg_loss:.4f}")
        
    print("[*] Training Complete! (Lưu ý: Script này chưa kèm code lưu model, bạn có thể tự thêm torch.save)")

if __name__ == "__main__":
    main()
