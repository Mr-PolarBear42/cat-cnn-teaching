import torch
import torch.nn as nn

try:
    from Code.CNN import CAT_CNN
    from Code.Train import create_dataloader
except ModuleNotFoundError:
    from CNN import CAT_CNN
    from Train import create_dataloader

def evaluate_model(model, dataloader, criterion=None, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, *_ in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss,accuracy,correct,total
    
    
def evaluate_from_path(model_path: str, dataloader, criterion=None, device=None):
    # Initialize model
    model = CAT_CNN()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    csv_path = "Dataset/images.csv"
    img_dir = "Dataset/images"
    
    # Create and dataloader if None is provided
    if dataloader is None:
        dataloader = create_dataloader(csv_path=csv_path, images_path=img_dir, batch_size=8, shuffle=True,eval=True)
    print(f"Evaluating model from path: {model_path}")
    loss,accuracy,correct,total = evaluate_model(model, dataloader, criterion=criterion, device=device)
    print(f"Evaluation results for model {model_path}:")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")