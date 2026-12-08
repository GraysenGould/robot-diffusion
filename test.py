import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from train import DiffusionSampler
from UNet_2D import UNet

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    timesteps = 500
    model = UNet(in_channels=1, heads=2, dim_head=16, time_emb_dim=64)
    sampler = DiffusionSampler(timesteps, 'cosine').to(device)

    ## load in the model
    model.load_state_dict(torch.load('model.pt', map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    xT = torch.randn(16, 1, 28, 28, device=device)
    x0_hat = sampler.p_sample_loop(model, xT)

    grid = make_grid(x0_hat.clamp(0, 1), nrow=4)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('generated_mnist.png', dpi=300)
    #plt.show()
