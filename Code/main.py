import torch

try:
    from Code.CNN import CAT_CNN
    from Code.Dataset import Cat_Dataset  # type: ignore
    from Code.Train import train_from_scratch, train_from_pretrained
    from Code.Evaluate import evaluate_from_path
    from Code.Prediction import predict_from_path
except ModuleNotFoundError:
    from CNN import CAT_CNN
    from Dataset import Cat_Dataset  # type: ignore
    from Train import train_from_scratch, train_from_pretrained
    from Evaluate import evaluate_from_path
    from Prediction import predict_from_path

def check_valid_path(path: str) -> bool:
    """Checks if the given path is valid

    Args:
        path (str): The path to check
        
    Returns:
        bool: True if the path is valid, False otherwise
    """
    try:
        with open(path, 'r'):
            return True
    except FileNotFoundError:
        return False

def main():
    print("Choose an option:")
    print("1. Train the model from scratch")
    print("2. Load the pre-trained model and continue training")
    print("3. Load the pre-trained model and evaluate")
    print("4. Load the pre-trained model and make a prediction on one picture")
    print("9. Exit")
    input_choice = input("Enter your choice (1-4 or 9): ")
    if input_choice == "1":
        print("Enter the number of epochs for training (default is 10):")
        epochs_input = input().strip()
        epochs = int(epochs_input) if epochs_input.isdigit() else 10
        train_from_scratch(epochs)
        main()
    elif input_choice == "2":
        print("Enter the path to the pre-trained model (e.g., cat_cnn_model.pth):")
        model_path = input().strip()
        print("Enter the number of epochs for training (default is 10):")
        epochs_input = input().strip()
        epochs = int(epochs_input) if epochs_input.isdigit() else 10
        if not check_valid_path(model_path):
            print(f"Error: The model path '{model_path}' is invalid. Please check the path and try again.")
            main()
            return
        train_from_pretrained(model_path,epochs)
        main()
    elif input_choice == "3":
        print("Enter the path to the pre-trained model (e.g., cat_cnn_model.pth):")
        model_path = input().strip()
        if not check_valid_path(model_path):
            print(f"Error: The model path '{model_path}' is invalid. Please check the path and try again.")
            main()
            return
        evaluate_from_path(model_path, None)  # Dataloader will be created inside the function
        main()
    elif input_choice == "4":
        print("Enter the path to the pre-trained model (e.g., cat_cnn_model.pth):")
        model_path = input().strip()
        if not check_valid_path(model_path):
            print(f"Error: The model path '{model_path}' is invalid. Please check the path and try again.")
            main()
            return
        print("Enter the path to the image file for prediction:")
        image_path = input().strip()
        if not check_valid_path(image_path):
            print(f"Error: The image path '{image_path}' is invalid. Please check the path and try again.")
            main()
            return
        predict_from_path(model_path, image_path)
        main()
    elif input_choice == "9":
        print("Exiting...")
        return
    else:
        print("Invalid choice. Please try again.")
        main()

if __name__ == "__main__":
    main()