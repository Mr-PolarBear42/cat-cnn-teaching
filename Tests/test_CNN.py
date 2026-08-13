import pytest
import torch

from Code.CNN import CAT_CNN,simple_preprocess

num_dummy_classes=10

@pytest.fixture
def dummy_batch():
    """Generates a dummy batch of 4 RGB images of size 32x32."""
    torch.manual_seed(42)  # Deterministic seed for repeatable tests
    return torch.randint(0, 256, (4, 3, 256, 256))

@pytest.fixture
def model():
    """Provides an initialized CNN instance."""
    return CAT_CNN(num_classes=num_dummy_classes)

def test_simple_preprocess(dummy_batch):
    processed=simple_preprocess(dummy_batch)
    
    assert processed.shape == dummy_batch.shape
    assert processed.min()>= 0.0
    assert processed.max()<= 1.0
    
def test_cnn_output_shape(model, dummy_batch):
    input=simple_preprocess(dummy_batch)
    output=model(input)
    assert output.shape == (4,10)
    
def test_cnn_gradients(model, dummy_batch):
    inputs = simple_preprocess(dummy_batch)
    targets = torch.tensor([0, 1, 2, 3])  # Dummy class labels
    
    criterion = torch.nn.CrossEntropyLoss()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    
    # Check that conv2 weights received non-zero gradients
    assert model.conv2.weight.grad is not None
    assert torch.abs(model.conv2.weight.grad).sum() > 0
    
def test_cnn_wrong_input_size(model):
    wrong_input=simple_preprocess(torch.randint(0, 256, (1, 4, 512, 512)))
    with pytest.raises(RuntimeError): # Should return an error as the inputs are of size (B,3,256,256)
        model(wrong_input)
        
def test_wrong_dimensions_raises_error(model):
    # Provided: (32, 32) -> Missing batch and channel dimensions!
    wrong_dim_tensor = torch.randn(32, 32)
    
    with pytest.raises((RuntimeError, ValueError)):
        model(wrong_dim_tensor)
        
def test_model_eval_being_reproducable(model,dummy_batch):
    inputs = simple_preprocess(dummy_batch)
    model.eval()
    output1=model(inputs)
    output2=model(inputs)
    assert torch.equal(output1,output2)
    
    
@pytest.mark.parametrize("batch_size",[1,4,16])
def test_batch_flexibility(model,batch_size):
    inputs=torch.randn(batch_size,3,256,256)
    outputs=model(inputs)
    assert outputs.shape[0] == batch_size, f"Expected batch dimension {batch_size}, got {outputs.shape[0]}"
    assert outputs.shape[1] == num_dummy_classes, f"Expected classes {num_dummy_classes}, got {outputs.shape[1]}"