import torch

from CNN import CAT_CNN
from Dataset import Cat_Dataset #type: ignore
from Train import create_dataloader, train_model

def train_from_scratch(epochs: int = 10):
    # Define paths
    csv_path = "Dataset/images.csv"
    img_dir = "Dataset/images"
    
    # Create and dataloader
    dataloader = create_dataloader(csv_path=csv_path, images_path=img_dir, batch_size=32, shuffle=True)
    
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

def main():
    print("Choose an option:")
    print("1. Train the model from scratch")
    print("2. Load the pre-trained model and continue training")
    print("9. Exit")
    input_choice = input("Enter your choice (1, 2, or 9): ")
    if input_choice == "1":
        print("Enter the number of epochs for training (default is 10):")
        epochs_input = input().strip()
        epochs = int(epochs_input) if epochs_input.isdigit() else 10
        train_from_scratch(epochs)
    elif input_choice == "2":
        print("Enter the path to the pre-trained model (e.g., cat_cnn_model.pth):")
        model_path = input().strip()
        print("Enter the number of epochs for training (default is 10):")
        epochs_input = input().strip()
        epochs = int(epochs_input) if epochs_input.isdigit() else 10
        train_from_pretrained(model_path,epochs)
    elif input_choice == "9":
        print("Exiting...")
        return
    else:
        print("Invalid choice. Please try again.")
        main()

if __name__ == "__main__":
    main()