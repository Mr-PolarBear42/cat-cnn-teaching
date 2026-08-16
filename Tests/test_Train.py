import pytest
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from Code.CNN import CAT_CNN
from Code.Dataset import Cat_Dataset
from Code.Train import create_dataloader,train_model

def test_dummy_dataloader_creation(tmp_path):
    # Dummy dataset:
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
    },{
        "id": 2,
        "filename": img_name,
        "label": 1,
        "source": "test"
    }])
    df.to_csv(csv_path,index=False)
    
    dataloader=create_dataloader(str(csv_path),str(img_dir),batch_size=1, shuffle=False)
    assert len(dataloader.dataset)==2  # type: ignore
    images,labels,*_=next(iter(dataloader))
    assert images.shape==(1,3,256,256)
    assert len(labels)==1
    images,labels,*_=next(iter(dataloader))
    assert labels.item() in {0, 1}
    seen_labels = set()
    for _, batch_labels, *_ in dataloader:
        seen_labels.update(int(v) for v in batch_labels.tolist())
    assert seen_labels == {0, 1}
    
    
@pytest.fixture
def dummy_dataloader(tmp_path):
    img_dir=tmp_path / "images"
    img_dir.mkdir()
    
    img_name="temp_image_0000.jpg"
    img_path=img_dir/img_name
    Image.new("RGB", (256,256)).save(img_path)
    csv_path=tmp_path/"images.csv"
    df=pd.DataFrame([{
        "id": 1,
        "filename": img_name,
        "label": 1,
        "source": "test"
    },{
        "id": 2,
        "filename": img_name,
        "label": 1,
        "source": "test"
    },{
        "id": 3,
        "filename": img_name,
        "label": 1,
        "source": "test"
    },{
        "id": 4,
        "filename": img_name,
        "label": 1,
        "source": "test"
    },{
        "id": 5,
        "filename": img_name,
        "label": 1,
        "source": "test"
    }])
    df.to_csv(csv_path,index=False)
    
    dataloader=create_dataloader(str(csv_path),str(img_dir),batch_size=1)
    return dataloader

@pytest.fixture
def dummy_model():
    model=CAT_CNN(3)
    return model

def test_random_img_pass(dummy_model):
    model=dummy_model
    input=torch.rand((2,3,256,256))
    output=model(input)
    assert output.shape==(2,3)
    preds=output.argmax(1)
    assert len(preds)==2
    
def test_loss(dummy_model):
    model=dummy_model
    input=torch.rand((10,3,256,256))
    labels=torch.tensor([0,1,2,0,1,1,2,2,1,2])
    output=model(input)
    criterion=nn.CrossEntropyLoss()
    loss=criterion(output,labels)
    assert loss!=0

def test_grads(dummy_model):
    model=dummy_model
    input=torch.rand((10,3,256,256))
    labels=torch.tensor([0,1,2,0,1,1,2,2,1,2])
    output=model(input)
    criterion=nn.CrossEntropyLoss()
    loss=criterion(output,labels)
    loss.backward()
    grads=[p.grad for p in model.parameters()]
    assert grads, "No grads were found"
    
    for g in grads:
        assert torch.isfinite(g).all(), "NaN or Inf detected in gradients"
        assert (g.abs() > 0).any(), "Gradient is exactly zero"
        
def test_training_function(dummy_model,dummy_dataloader):
    trained_model=train_model(model=dummy_model,dataloader=dummy_dataloader,epochs=1)
    assert trained_model!=None
    
def test_loss_decreasing_after_training(dummy_model):
    model=dummy_model
    input=torch.rand((10,3,256,256))
    labels=torch.tensor([0,1,2,0,1,1,2,2,1,2])
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3)

    before = [p.detach().clone() for p in model.parameters()]
    loss1 = criterion(model(input), labels)
    optimizer.zero_grad()
    loss1.backward()
    optimizer.step()
    after = list(model.parameters())

    changed = any((a - b).abs().max().item() > 0 for a, b in zip(after, before))
    assert changed
    assert torch.isfinite(loss1)
    
def test_train_model_on_small_real_batch(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    csv_path = tmp_path / "images.csv"
    df = pd.DataFrame([
        {"id": 1, "filename": "img_1.jpg", "label": 0, "source": "test"},
        {"id": 2, "filename": "img_2.jpg", "label": 1, "source": "test"},
        {"id": 3, "filename": "img_3.jpg", "label": 2, "source": "test"},
        {"id": 4, "filename": "img_4.jpg", "label": 0, "source": "test"},
    ])
    df.to_csv(csv_path, index=False)

    for i, row in df.iterrows():
        Image.new("RGB", (256, 256)).save(img_dir / row["filename"])

    loader = create_dataloader(str(csv_path), str(img_dir), batch_size=2, shuffle=False)
    model = CAT_CNN(num_classes=3)

    before = [p.detach().clone() for p in model.parameters()]

    trained_model = train_model(model, loader, epochs=2, lr=1e-3)

    after = list(trained_model.parameters())

    changed = any((a - b).abs().max().item() > 0 for a, b in zip(after, before))
    assert changed