import torch
import torch.nn as nn
from PIL import Image

try:
    from CNN import CAT_CNN
    from Train import preprocess
except ModuleNotFoundError:
    from Code.CNN import CAT_CNN
    from Code.Train import preprocess

def predict(model, image_tensor, device=None):
    """Predicts the class of a single image tensor using the provided model.

    Args:
        model (nn.Module): The trained model to use for prediction.
        image_tensor (torch.Tensor): A tensor representing the image to predict.
        device (torch.device, optional): The device to run the prediction on. 
                                          Defaults to None, which uses CUDA if available.

    Returns:
        int: The predicted class index.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        logits = model(image_tensor.unsqueeze(0))  # Add batch dimension
        probs = nn.functional.softmax(logits, dim=1)
        predicted_class = logits.argmax(dim=1).item()
        probability = probs[0, predicted_class].item()
    
    return predicted_class,probability

def predict_from_path(model_path: str, image_path, device=None):
    """Predicts the class of a single image from a file path using the provided model.

    Args:
        model_path (str): Path to the trained model's state dictionary.
        image_path (str): Path to the image file to predict.
        device (torch.device, optional): The device to run the prediction on. 
                                          Defaults to None, which uses CUDA if available.

    Returns:
        int: The predicted class index.
    """
    # Load the model
    model = CAT_CNN()
    model.load_state_dict(torch.load(model_path))
    
    # Preprocess the image
    transform = preprocess(True)
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image)
    
    # Predict
    predicted_class, probability = predict(model, image_tensor, device=device)
    print(f"Predicted class: {predicted_class} with probability: {probability:.4f}")
    return predicted_class, probability