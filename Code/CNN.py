import torch
import torch.nn as nn
import torch.nn.functional as F



def simple_preprocess(tensor: torch.Tensor) -> torch.Tensor:
    """Normalizes image tensor from [0, 255] to [0.0, 1.0]."""
    return tensor.float() / 255.0

class CAT_CNN(nn.Module):
    """A Simple CNN for matching Selfie-Images to Labels(Cat-Pictures)"""
    def __init__(self,num_classes=12):
        super().__init__()
        # Input: (B,3,256,256)
        self.conv1=nn.Sequential(
            nn.Conv2d(3,8,3,1,padding=1), # (B,8,256,256)
            nn.ReLU(),
            nn.Conv2d(8,16,3,1,padding=1), # (B,16,256,256)
            nn.ReLU(),
            nn.Conv2d(16,32,3,1,padding=1), # (B,32,256,256)
            nn.ReLU(),
        )
        self.batchnorm1=nn.BatchNorm2d(32)
        self.pool1=nn.MaxPool2d(2,2) # (B,32,128,128)
        self.conv2=nn.Conv2d(32,32,3,1,padding=1)  # (B,32,128,128)
        self.pool2=nn.MaxPool2d(2,2) # (B,16,64,64)
        self.pool3=nn.MaxPool2d(2,2) # (B,16,32,32)
        self.dropout=nn.Dropout(p=0.5)
        self.fc=nn.Linear(32*32*32,num_classes)
        
    def forward(self,x):
        """Default forward layer

        Args:
            x (torch.Tensor): torch.Tensor of shape (B,3,256,256)

        Returns:
            torch.Tensor: torch.Tensor of shape (B,num_classes) with the logits of the classes
        """
        x=self.conv1(x)
        x=self.batchnorm1(x)
        x=self.pool1(x)
        x=self.conv2(x)
        x=self.pool2(x)
        x=self.pool3(x)
        x=torch.flatten(x,1)
        x=self.dropout(x)
        x=self.fc(x)
        return x