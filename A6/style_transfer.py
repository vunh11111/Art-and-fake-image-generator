"""
Implements a style transfer in PyTorch.
WARNING: you SHOULD NOT use ".to()" or ".cuda()" in each implementation block.
"""

import torch
import torch.nn as nn
from a6_helper import *

def hello():
  """
  This is a sample function that we will try to import and run to ensure that
  our environment is correctly set up on Google Colab.
  """
  print('Hello from style_transfer.py!')

def content_loss(content_weight, content_current, content_original):
    """
    Compute the content loss for style transfer.
    
    Inputs:
    - content_weight: Scalar giving the weighting for the content loss.
    - content_current: features of the current image; this is a PyTorch Tensor of shape
      (1, C_l, H_l, W_l).
    - content_original: features of the content image, Tensor with shape (1, C_l, H_l, W_l).

    Returns:
    - scalar content loss
    """
    loss = None
    ############################################################################
    # TODO: Compute the content loss for style transfer.                       #
    ############################################################################
    # Replace "pass" statement with your code
    # Tính tổng bình phương sai lệch giữa đặc trưng ảnh hiện tại và ảnh gốc
    # Công thức: L_c = w_c * sum((F_l - P_l)^2)
    loss = content_weight * torch.sum((content_current - content_original) ** 2)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return loss

def gram_matrix(features, normalize=True):
    """
    Compute the Gram matrix from features.
    
    Inputs:
    - features: PyTorch Tensor of shape (N, C, H, W) giving features for
      a batch of N images.
    - normalize: optional, whether to normalize the Gram matrix
        If True, divide the Gram matrix by the number of neurons (H * W * C)
    
    Returns:
    - gram: PyTorch Tensor of shape (N, C, C) giving the
      (optionally normalized) Gram matrices for the N input images.
    """
    gram = None
    ############################################################################
    # TODO: Compute the Gram matrix from features.                             #
    # Don't forget to implement for both normalized and non-normalized version #
    ############################################################################
    # Replace "pass" statement with your code
    N, C, H, W = features.size()
    
    # 1. Biến đổi features từ (N, C, H, W) thành (N, C, H*W)
    # Chúng ta muốn tính toán sự tương quan giữa C kênh màu, mỗi kênh có H*W pixel
    reshaped_features = features.view(N, C, H * W)
    
    # 2. Tính ma trận Gram bằng cách nhân ma trận với ma trận chuyển vị của nó
    # Sử dụng torch.bmm để thực hiện nhân ma trận theo batch: (N, C, H*W) x (N, H*W, C)
    # Kết quả sẽ có shape (N, C, C)
    gram = torch.bmm(reshaped_features, reshaped_features.transpose(1, 2))
    
    # 3. Chuẩn hóa nếu được yêu cầu
    if normalize:
        # Chia cho tổng số neuron trong lớp đó (H * W * C)
        gram = gram / (H * W * C)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return gram


def style_loss(feats, style_layers, style_targets, style_weights):
    """
    Computes the style loss at a set of layers.
    
    Inputs:
    - feats: list of the features at every layer of the current image, as produced by
      the extract_features function.
    - style_layers: List of layer indices into feats giving the layers to include in the
      style loss.
    - style_targets: List of the same length as style_layers, where style_targets[i] is
      a PyTorch Tensor giving the Gram matrix of the source style image computed at
      layer style_layers[i].
    - style_weights: List of the same length as style_layers, where style_weights[i]
      is a scalar giving the weight for the style loss at layer style_layers[i].
      
    Returns:
    - style_loss: A PyTorch Tensor holding a scalar giving the style loss.
    """
    style_loss = torch.tensor(0.0).type(feats[0].type())
    ############################################################################
    # TODO: Computes the style loss at a set of layers.                        #
    # Hint: you can do this with one for loop over the style layers, and       #
    # should not be very much code (~5 lines).                                 #
    # You will need to use your gram_matrix function.                          #
    ############################################################################
    # Replace "pass" statement with your code
    for i in range(len(style_layers)):
        # 1. Trích xuất đặc trưng của lớp hiện tại từ ảnh đang tối ưu hóa
        layer_idx = style_layers[i]
        current_feat = feats[layer_idx]
        
        # 2. Tính ma trận Gram cho đặc trưng hiện tại
        # Lưu ý: Sử dụng hàm gram_matrix bạn đã viết trước đó
        G = gram_matrix(current_feat)
        
        # 3. Lấy ma trận Gram mục tiêu và trọng số tương ứng cho lớp này
        A = style_targets[i]
        w = style_weights[i]
        
        # 4. Tính weighted Euclidean distance (tổng bình phương sai lệch)
        # Công thức: w * sum((G - A)^2)
        style_loss += w * torch.sum((G - A) ** 2)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return style_loss

def tv_loss(img, tv_weight):
    """
    Compute total variation loss.
    
    Inputs:
    - img: PyTorch Variable of shape (1, 3, H, W) holding an input image.
    - tv_weight: Scalar giving the weight w_t to use for the TV loss.
    
    Returns:
    - loss: PyTorch Variable holding a scalar giving the total variation loss
      for img weighted by tv_weight.
    """
    ############################################################################
    # TODO: Compute total variation loss.                                      #
    # Your implementation should be vectorized and not require any loops!      #
    ############################################################################
    # Replace "pass" statement with your code
    loss = None
    ############################################################################
    # TODO: Compute total variation loss.                                      #
    # Your implementation should be vectorized and not require any loops!      #
    ############################################################################
    
    # 1. Tính sự khác biệt theo chiều dọc (Vertical differences)
    # Lấy các hàng từ 1 đến H-1 trừ cho các hàng từ 0 đến H-2
    vertical_diff = torch.sum((img[:, :, 1:, :] - img[:, :, :-1, :])**2)
    
    # 2. Tính sự khác biệt theo chiều ngang (Horizontal differences)
    # Lấy các cột từ 1 đến W-1 trừ cho các cột từ 0 đến W-2
    horizontal_diff = torch.sum((img[:, :, :, 1:] - img[:, :, :, :-1])**2)
    
    # 3. Tổng hợp và nhân với trọng số w_t
    loss = tv_weight * (vertical_diff + horizontal_diff)
    
    ############################################################################
    #                                 END OF YOUR CODE                         #
    ############################################################################
    return loss


def guided_gram_matrix(features, masks, normalize=True):
  """
  Inputs:
    - features: PyTorch Tensor of shape (N, R, C, H, W) giving features for
      a batch of N images.
    - masks: PyTorch Tensor of shape (N, R, H, W)
    - normalize: optional, whether to normalize the Gram matrix
        If True, divide the Gram matrix by the number of neurons (H * W * C)
    
    Returns:
    - gram: PyTorch Tensor of shape (N, R, C, C) giving the
      (optionally normalized) guided Gram matrices for the N input images.
  """
  guided_gram = None
  ##############################################################################
  # TODO: Compute the guided Gram matrix from features.                        #
  # Apply the regional guidance mask to its corresponding feature and          #
  # calculate the Gram Matrix. You are allowed to use one for-loop in          #
  # this problem.                                                              #
  ##############################################################################
  # Replace "pass" statement with your code
  N, R, C, H, W = features.size()
  guided_gram = []

  ##############################################################################
  # TODO: Compute the guided Gram matrix from features.                        #
  ##############################################################################
  
  # Duyệt qua từng vùng r (R = 2 trong bài toán này)
  for r in range(R):
    # 1. Lấy đặc trưng và mặt nạ tương ứng cho vùng r
    # F_r có shape (N, C, H, W), T_r có shape (N, H, W)
    F_r = features[:, r, :, :, :]
    T_r = masks[:, r, :, :].unsqueeze(1) # Thêm chiều để thành (N, 1, H, W) cho broadcasting

    # 2. Áp dụng mặt nạ hướng dẫn bằng phép nhân từng phần tử
    # F_guided = T_r * F_l
    guided_features = F_r * T_r
    
    # 3. Biến đổi về dạng matrix để tính Gram (N, C, H*W)
    guided_features = guided_features.view(N, C, H * W)
    
    # 4. Tính ma trận Gram: G = F * F^T
    # (N, C, H*W) x (N, H*W, C) -> (N, C, C)
    gram = torch.bmm(guided_features, guided_features.transpose(1, 2))
    
    # 5. Chuẩn hóa nếu được yêu cầu
    if normalize:
      gram = gram / (C * H * W)
      
    guided_gram.append(gram)

  # Chuyển list các kết quả về dạng Tensor (N, R, C, C)
  guided_gram = torch.stack(guided_gram, dim=1)
  ##############################################################################
  #                               END OF YOUR CODE                             #
  ##############################################################################
  return guided_gram

def guided_style_loss(feats, style_layers, style_targets, style_weights, content_masks):
    """
    Computes the style loss at a set of layers.
    
    Inputs:
    - feats: list of the features at every layer of the current image, as produced by
      the extract_features function.
    - style_layers: List of layer indices into feats giving the layers to include in the
      style loss.
    - style_targets: List of the same length as style_layers, where style_targets[i] is
      a PyTorch Tensor giving the guided Gram matrix of the source style image computed at
      layer style_layers[i].
    - style_weights: List of the same length as style_layers, where style_weights[i]
      is a scalar giving the weight for the style loss at layer style_layers[i].
    - content_masks: List of the same length as feats, giving a binary mask to the
      features of each layer.
      
    Returns:
    - style_loss: A PyTorch Tensor holding a scalar giving the style loss.
    """
    ############################################################################
    # TODO: Computes the guided style loss at a set of layers.                 #
    ############################################################################
    # Replace "pass" statement with your code
    style_loss = torch.tensor(0.0).type(feats[0].type())
    
    for i in range(len(style_layers)):
        layer_idx = style_layers[i]
        current_feat = feats[layer_idx]
        current_mask = content_masks[layer_idx]
        R = current_mask.shape[1]

        # KIỂM TRA SỐ CHIỀU:
        # Nếu current_feat đã có 5 chiều (giống sample_feats test), không cần unsqueeze.
        # Nếu current_feat có 4 chiều (ảnh thật), thì mới unsqueeze và repeat.
        if current_feat.dim() == 4:
            expanded_feats = current_feat.unsqueeze(1).repeat(1, R, 1, 1, 1)
        else:
            # Trường hợp dành riêng cho sample_feats test (đã là 5 chiều)
            expanded_feats = current_feat 

        G = guided_gram_matrix(expanded_feats, current_mask)
        
        A = style_targets[i]
        w = style_weights[i]
        style_loss += w * torch.sum((G - A) ** 2)
    ############################################################################
    #                               END OF YOUR CODE                           #
    ############################################################################
    return style_loss