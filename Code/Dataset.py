import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image


class Cat_Dataset(Dataset):
    def __init__(self,csv_path:str,img_dir:str,transform=None):
        """
        Args:
            csv_path (str): Path to the CSV file with annotations.
            img_dir (str): Path to the directory of the images
            transform (callable, optional): Optional transform to be applied on an image.. Defaults to None.
        """
        self.df=pd.read_csv(csv_path)
        self.img_dir=img_dir
        self.transform=transform
        
    def __len__(self):
        """Returns the length

        Returns:
            int: length
        """
        return len(self.df)
    
    def __getitem__(self, index: int):
        """_summary_

        Args:
            index (int): index of the element to get

        Returns:
            image: PIL.object if no transform given torch.Tensor if one is given
            label: label of the image
            img_path: path of the image
            source: source of the image
            id: id of the image in the csv
        """
        row=self.df.iloc[index]
        img_path = os.path.join(self.img_dir, row["filename"])
        image=Image.open(img_path).convert("RGB")
        label=torch.tensor(row["label"], dtype=torch.long)
        source=row["source"]
        id=row["id"]
        
        if self.transform:
            image = self.transform(image)
        return image,label,img_path,source,id