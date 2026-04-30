from __future__ import print_function

import torch
import torch.utils.data
from torch import nn, optim
import torch.nn.functional as F

NOISE_DIM = 96


def hello_gan():
    print("Hello from gan.py!")


def sample_noise(batch_size, noise_dim, dtype=torch.float, device="cpu"):
    """
    Generate a PyTorch Tensor of uniform random noise.

    Input:
    - batch_size: Integer giving the batch size of noise to generate.
    - noise_dim: Integer giving the dimension of noise to generate.

    Output:
    - A PyTorch Tensor of shape (batch_size, noise_dim) containing uniform
      random noise in the range (-1, 1).
    """
    noise = None
    ##############################################################################
    # TODO: Implement sample_noise.                                              #
    ##############################################################################
    # Replace "pass" statement with your code
    noise = torch.rand(batch_size, noise_dim, dtype=dtype, device=device) * 2 - 1

    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################

    return noise


def discriminator():
    """
    Build and return a PyTorch nn.Sequential model implementing the architecture
    in the notebook.
    """
    model = None
    ############################################################################
    # TODO: Implement discriminator.                                           #
    ############################################################################
    # Replace "pass" statement with your code
    model = nn.Sequential(
        # Lớp FC đầu tiên: 784 -> 256
        nn.Flatten(), # Đảm bảo đầu vào (N, 1, 28, 28) được trải phẳng thành (N, 784)
        nn.Linear(784, 256),
        nn.LeakyReLU(negative_slope=0.01),
        
        # Lớp FC thứ hai: 256 -> 256
        nn.Linear(256, 256),
        nn.LeakyReLU(negative_slope=0.01),
        
        # Lớp FC cuối cùng: 256 -> 1
        nn.Linear(256, 1)
    )
    ############################################################################
    #                             END OF YOUR CODE                             #
    ############################################################################
    return model


def generator(noise_dim=NOISE_DIM):
    """
    Build and return a PyTorch nn.Sequential model implementing the architecture
    in the notebook.
    """
    model = None
    ############################################################################
    # TODO: Implement generator.                                               #
    ############################################################################
    # Replace "pass" statement with your code
    model = nn.Sequential(
        # Lớp FC đầu tiên: noise_dim -> 1024
        nn.Linear(noise_dim, 1024),
        nn.ReLU(),
        
        # Lớp FC thứ hai: 1024 -> 1024
        nn.Linear(1024, 1024),
        nn.ReLU(),
        
        # Lớp FC cuối cùng: 1024 -> 784
        nn.Linear(1024, 784),
        # TanH giúp đưa giá trị pixel về khoảng [-1, 1]
        nn.Tanh()
    )
    ############################################################################
    #                             END OF YOUR CODE                             #
    ############################################################################

    return model


def discriminator_loss(logits_real, logits_fake):
    """
    Computes the discriminator loss described above.

    Inputs:
    - logits_real: PyTorch Tensor of shape (N,) giving scores for the real data.
    - logits_fake: PyTorch Tensor of shape (N,) giving scores for the fake data.

    Returns:
    - loss: PyTorch Tensor containing (scalar) the loss for the discriminator.
    """
    loss = None
    ##############################################################################
    # TODO: Implement discriminator_loss.                                        #
    ##############################################################################
    # Replace "pass" statement with your code
    N = logits_real.size(0)
    
    # Tạo nhãn thực (1) cho ảnh thật và nhãn giả (0) cho ảnh giả
    # Lưu ý: sử dụng device và dtype từ logits để đảm bảo tính nhất quán
    true_labels = torch.ones(N, device=logits_real.device).view(-1,1)
    fake_labels = torch.zeros(N, device=logits_fake.device).view(-1,1)
    
    # Tính loss cho phần dữ liệu thật: D(x) nên gần bằng 1
    loss_real = F.binary_cross_entropy_with_logits(logits_real, true_labels)
    
    # Tính loss cho phần dữ liệu giả: D(G(z)) nên gần bằng 0
    loss_fake = F.binary_cross_entropy_with_logits(logits_fake, fake_labels)
    
    # Tổng loss của discriminator là trung bình cộng của hai thành phần này
    loss = loss_real + loss_fake
    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################
    return loss


def generator_loss(logits_fake):
    """
    Computes the generator loss described above.

    Inputs:
    - logits_fake: PyTorch Tensor of shape (N,) giving scores for the fake data.

    Returns:
    - loss: PyTorch Tensor containing the (scalar) loss for the generator.
    """
    loss = None
    ##############################################################################
    # TODO: Implement generator_loss.                                            #
    ##############################################################################
    # Replace "pass" statement with your code
    N = logits_fake.size(0)
    device = logits_fake.device
    
    # Generator muốn Discriminator phân loại ảnh giả là "True" (nhãn 1)
    true_labels = torch.ones(N, device=device).view(-1,1)
    
    # Tính loss: so sánh kết quả của Discriminator trên ảnh giả với nhãn "True"
    loss = F.binary_cross_entropy_with_logits(logits_fake, true_labels)
    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################
    return loss


def get_optimizer(model):
    """
    Construct and return an Adam optimizer for the model with learning rate 1e-3,
    beta1=0.5, and beta2=0.999.

    Input:
    - model: A PyTorch model that we want to optimize.

    Returns:
    - An Adam optimizer for the model with the desired hyperparameters.
    """
    optimizer = None
    ##############################################################################
    # TODO: Implement optimizer.                                                 #
    ##############################################################################
    # Replace "pass" statement with your code
    optimizer = optim.Adam(
        model.parameters(), 
        lr=1e-3, 
        betas=(0.5, 0.999)
    )
    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################
    return optimizer


def ls_discriminator_loss(scores_real, scores_fake):
    """
    Compute the Least-Squares GAN loss for the discriminator.

    Inputs:
    - scores_real: PyTorch Tensor of shape (N,) giving scores for the real data.
    - scores_fake: PyTorch Tensor of shape (N,) giving scores for the fake data.

    Outputs:
    - loss: A PyTorch Tensor containing the loss.
    """
    loss = None
    ##############################################################################
    # TODO: Implement ls_discriminator_loss.                                     #
    ##############################################################################
    # Replace "pass" statement with your code
    # Tính sai phân bình phương cho ảnh thật (đối mặt với mục tiêu là 1)
    loss_real = 0.5 * torch.mean((scores_real - 1) ** 2)
    
    # Tính sai phân bình phương cho ảnh giả (đối mặt với mục tiêu là 0)
    loss_fake = 0.5 * torch.mean(scores_fake ** 2)
    
    loss = loss_real + loss_fake
    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################
    return loss


def ls_generator_loss(scores_fake):
    """
    Computes the Least-Squares GAN loss for the generator.

    Inputs:
    - scores_fake: PyTorch Tensor of shape (N,) giving scores for the fake data.

    Outputs:
    - loss: A PyTorch Tensor containing the loss.
    """
    loss = None
    ##############################################################################
    # TODO: Implement ls_generator_loss.                                         #
    ##############################################################################
    # Replace "pass" statement with your code
    # Generator muốn Discriminator tin rằng ảnh giả là thật (mục tiêu là 1)
    loss = 0.5 * torch.mean((scores_fake - 1) ** 2)
    ##############################################################################
    #                              END OF YOUR CODE                              #
    ##############################################################################
    return loss


def build_dc_classifier():
    """
    Build and return a PyTorch nn.Sequential model for the DCGAN discriminator
    implementing the architecture in the notebook.
    """
    model = None
    ############################################################################
    # TODO: Implement build_dc_classifier.                                     #
    ############################################################################
    # Replace "pass" statement with your code
    model = nn.Sequential(
        # 1. Reshape từ vector 784 về ảnh 1x28x28
        nn.Unflatten(1, (1, 28, 28)),
        
        # 2. Conv2D: 32 Filters, 5x5, Stride 1
        # Output size: (28 - 5 + 2*0)/1 + 1 = 24 -> (N, 32, 24, 24)
        nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5, stride=1),
        nn.LeakyReLU(0.01),
        
        # 3. Max Pool 2x2, Stride 2 -> Output: (N, 32, 12, 12)
        nn.MaxPool2d(kernel_size=2, stride=2),
        
        # 4. Conv2D: 64 Filters, 5x5, Stride 1
        # Output size: (12 - 5 + 2*0)/1 + 1 = 8 -> (N, 64, 8, 8)
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1),
        nn.LeakyReLU(0.01),
        
        # 5. Max Pool 2x2, Stride 2 -> Output: (N, 64, 4, 4)
        nn.MaxPool2d(kernel_size=2, stride=2),
        
        # 6. Flatten để đưa vào lớp FC -> Output: (N, 64*4*4)
        nn.Flatten(),
        
        # 7. Fully Connected: output size 4 * 4 * 64 = 1024
        nn.Linear(4 * 4 * 64, 4 * 4 * 64),
        nn.LeakyReLU(0.01),
        
        # 8. Fully Connected cuối cùng: output size 1
        nn.Linear(4 * 4 * 64, 1)
    )
    ############################################################################
    #                             END OF YOUR CODE                             #
    ############################################################################

    return model


def build_dc_generator(noise_dim=NOISE_DIM):
    """
    Build and return a PyTorch nn.Sequential model implementing the DCGAN
    generator using the architecture described in the notebook.
    """
    model = None
    ############################################################################
    # TODO: Implement build_dc_generator.                                      #
    ############################################################################
    # Replace "pass" statement with your code
    model = nn.Sequential(
        # 1. FC 1: noise_dim -> 1024
        nn.Linear(noise_dim, 1024),
        nn.ReLU(),
        nn.BatchNorm1d(1024),
        
        # 2. FC 2: 1024 -> 7 * 7 * 128 (6272)
        nn.Linear(1024, 7 * 7 * 128),
        nn.ReLU(),
        nn.BatchNorm1d(7 * 7 * 128),
        
        # 3. Reshape thành Tensor ảnh: (N, 128, 7, 7)
        nn.Unflatten(1, (128, 7, 7)),
        
        # 4. ConvTranspose2d 1: Upsample từ 7x7 lên 14x14
        # (7-1)*2 - 2*1 + (4-1) + 1 = 12 - 2 + 3 + 1 = 14
        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        nn.ReLU(),
        nn.BatchNorm2d(64),
        
        # 5. ConvTranspose2d 2: Upsample từ 14x14 lên 28x28
        # (14-1)*2 - 2*1 + (4-1) + 1 = 26 - 2 + 3 + 1 = 28
        nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
        nn.Tanh(),
        
        # 6. Flatten về vector 784 để khớp với yêu cầu output
        nn.Flatten()
    )
    ############################################################################
    #                             END OF YOUR CODE                             #
    ############################################################################

    return model
