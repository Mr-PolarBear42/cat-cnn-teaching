import pytest
import pandas as pd
import torch
from PIL import Image
from Code.Dataset import Cat_Dataset
from torchvision import transforms

def test_creating_dataset(tmp_path):
    img_dir=tmp_path / "images"
    img_dir.mkdir()
    
    img_name="temp_image_0000.jpg"
    img_path=img_dir/img_name
    Image.new("RGB", (256,256)).save(img_path)
    csv_path=tmp_path/"images.csv"
    df=pd.DataFrame([{
        "id": 1,
        "filename": img_name,
        "label": 0,
        "source": "test"
    }])
    df.to_csv(csv_path,index=False)
    
    Dataset=Cat_Dataset(str(csv_path),str(img_dir))
    
    assert len(Dataset)==1
    image, label, filename,source,id = Dataset[0]
    assert isinstance(image, Image.Image)  # torch.Tensor if transform applied (tested later)
    assert label == 0

def test_creating_dataset_with_transform(tmp_path):
    img_dir=tmp_path / "images"
    img_dir.mkdir()
    
    img_name="temp_image_0000.jpg"
    img_path=img_dir/img_name
    Image.new("RGB", (512,512)).save(img_path) # large images to resize
    csv_path=tmp_path/"images.csv"
    df=pd.DataFrame([{
        "id": 1,
        "filename": img_name,
        "label": 0,
        "source": "test"
    }])
    df.to_csv(csv_path,index=False)
    transform=transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor()
    ])
    Dataset=Cat_Dataset(str(csv_path),str(img_dir),transform)
    
    assert len(Dataset)==1
    image, label, filename,source,id = Dataset[0]
    assert isinstance(image, torch.Tensor)
    assert label == 0


def dummy_transform():
    transform=transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor()
    ])
    return transform

@pytest.fixture
def dummy_dataset(tmp_path):
    img_dir=tmp_path / "images"
    img_dir.mkdir()
    
    img_name="temp_image_0000.jpg"
    img_path=img_dir/img_name
    Image.new("RGB", (512,512)).save(img_path)
    csv_path=tmp_path/"images.csv"
    df=pd.DataFrame([{
        "id": 1,
        "filename": img_name,
        "label": 0,
        "source": "test"
    },{
        "id": 2,
        "filename": img_name,
        "label": 1,
        "source": "test"
    },{
        "id": 3,
        "filename": img_name,
        "label": 2,
        "source": "test"
    },{
        "id": 4,
        "filename": img_name,
        "label": 3,
        "source": "test"
    }])
    df.to_csv(csv_path,index=False)
    
    dataset=Cat_Dataset(str(csv_path),str(img_dir),transform=dummy_transform())
    return dataset

def test_bigger_datasets(dummy_dataset):
    dataset=dummy_dataset
    assert len(dataset)==4
    first_item_image,_,_,_,first_item_id=dataset[0]
    assert first_item_id==1
    assert isinstance(first_item_image,torch.Tensor)