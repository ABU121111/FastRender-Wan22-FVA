"""Write only the frozen VGG conv tensors and DISTS coefficients for offline reuse."""
import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--vgg",type=Path,default=Path("models/vgg16.pth"))
    parser.add_argument("--dists",type=Path,default=Path("models/dists.pt"))
    args = parser.parse_args()
    out = args.directory / "models"
    out.mkdir(exist_ok=True,parents=True)
    if any((out / name).exists() for name in ("vgg16.pth","dists.pt")):
        raise FileExistsError("Choose a new directory to avoid replacing model files")
    vgg = torch.load(args.vgg,map_location="cpu",weights_only=True)
    conv = {k:v for k,v in vgg.items() if k.startswith("features.")}
    dists = torch.load(args.dists,map_location="cpu",weights_only=True)
    if len(conv)!=26 or set(dists)!={"alpha","beta"}:
        raise ValueError("Expected torchvision VGG16 and official DISTS weights")
    torch.save(conv,out/"vgg16.pth")
    torch.save(dists,out/"dists.pt")


if __name__ == "__main__":
    main()
