import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision import transforms

try:
    from Code.CNN import CAT_CNN
    from Code.Dataset import Cat_Dataset  # type: ignore
except ModuleNotFoundError:
    from CNN import CAT_CNN
    from Dataset import Cat_Dataset  # type: ignore

def preprocess(Eval=False):
    """Returns a simple preproces for the image dataset

    Returns:
        torchvision.transforms: A transform for the image dataset
    """
    if Eval:
        transform=transforms.Compose([
            transforms.Resize((256,256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform
    
    transform=transforms.Compose([
        transforms.Resize((256,256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=45),
        transforms.RandomSolarize(threshold=0.1),
        transforms.ColorJitter(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform


def create_dataloader(csv_path: str,images_path: str ,batch_size=16,shuffle=True,eval=False) -> DataLoader:
    """Creates a dataloader for training the model

    Args:
        csv_path (string): The path to the .csv file
        images_path (str): Path to the image directory
        batch_size (int, optional): Batch Size. Defaults to 16.
        shuffle (bool, optional): Shuffle. Defaults to True.

    Returns:
        DataLoader: A Dataloader for training
    """
    dataset=Cat_Dataset(csv_path=csv_path,img_dir=images_path,transform=preprocess(eval))
    dataloader=DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )
    return dataloader

def train_model(model,dataloader,epochs=10,lr=1e-3):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    
    for epoch in range(epochs):
        model.train()
        running_loss=0.0
        for images,labels,*_ in dataloader:
            images=images.to(device)
            labels=labels.to(device)
            
            optimizer.zero_grad()
            logits=model(images)
            loss=criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss+=loss.item() * images.size(0)
        avg_loss = running_loss /len(dataloader.dataset)
        print(f"Epoch {epoch+1} finished with avg. loss of {avg_loss}")
        
    print(f"Training has finished after {epochs} epochs.")
    return model

def train_from_scratch(epochs: int = 10):
    # Define paths
    csv_path = "Dataset/images.csv"
    img_dir = "Dataset/images"
    
    # Create and dataloader
    dataloader = create_dataloader(csv_path=csv_path, images_path=img_dir, batch_size=8, shuffle=True)
    
    # Initialize model
    model = CAT_CNN()
    
    
    print("Starting training...")
    # Train the model
    model=train_model(model, dataloader, epochs=epochs)
    model_path = "cat_cnn_model.pth"
    torch.save(model.state_dict(), model_path)

def train_from_pretrained(model_path: str,epochs: int = 10):
    # Define paths
    csv_path = "Dataset/images.csv"
    img_dir = "Dataset/images"
    
    # Create and dataloader
    dataloader = create_dataloader(csv_path=csv_path, images_path=img_dir, batch_size=32, shuffle=True)
    
    # Initialize model
    model = CAT_CNN()
    model.load_state_dict(torch.load(model_path))
    
    print("Starting training from pre-trained model...")
    # Train the model
    model=train_model(model, dataloader, epochs=epochs)
    torch.save(model.state_dict(), model_path)