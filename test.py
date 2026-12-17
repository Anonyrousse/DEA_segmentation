import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(device)

device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

#device = torch.device("cuda:0") if torch.cuda.isavailable(torch.device=("cpu"))