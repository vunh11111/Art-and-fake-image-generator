"""
Implements a network visualization in PyTorch.
Make sure to write device-agnostic code. For any function, initialize new tensors
on the same device as input tensors
"""

import torch


def hello():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Hello from network_visualization.py!")


def compute_saliency_maps(X, y, model):
    """
    Compute a class saliency map using the model for images X and labels y.

    Input:
    - X: Input images; Tensor of shape (N, 3, H, W)
    - y: Labels for X; LongTensor of shape (N,)
    - model: A pretrained CNN that will be used to compute the saliency map.

    Returns:
    - saliency: A Tensor of shape (N, H, W) giving the saliency maps for the input
    images.
    """
    # Make input tensor require gradient
    X.requires_grad_()

    saliency = None
    ##############################################################################
    # TODO: Implement this function. Perform a forward and backward pass through #
    # the model to compute the gradient of the correct class score with respect  #
    # to each input image. You first want to compute the loss over the correct   #
    # scores (we'll combine losses across a batch by summing), and then compute  #
    # the gradients with a backward pass.                                        #
    # Hint: X.grad.data stores the gradients                                     #
    ##############################################################################
    # Replace "pass" statement with your code
    # Đảm bảo mô hình ở chế độ eval (không dropout, batchnorm cố định)
    model.eval()
    
    # Cho phép tính gradient trên X
    X.requires_grad_()

    saliency = None
    ##############################################################################
    # 1. Forward pass để tính điểm số (logits)
    scores = model(X) # shape (N, C)

    # 2. Lấy ra điểm số của các lớp đúng (correct class scores)
    # scores.gather(1, y.view(-1, 1)) trả về tensor shape (N, 1) chứa score của lớp y
    correct_scores = scores.gather(1, y.view(-1, 1)).squeeze() # shape (N,)

    # 3. Backward pass: tính đạo hàm của tổng điểm số lớp đúng đối với X
    # Chúng ta dùng .sum() vì đề bài yêu cầu combine losses bằng cách cộng tổng
    correct_scores.sum().backward()

    # 4. Tính Saliency Map từ gradient của X
    # Saliency map là giá trị tuyệt đối lớn nhất của gradient qua các kênh màu (C=3)
    # X.grad có shape (N, 3, H, W)
    grads = X.grad.data
    saliency, _ = torch.max(grads.abs(), dim=1) # lấy max theo chiều kênh màu -> (N, H, W)
    ##############################################################################
    #               END OF YOUR CODE                                             #
    ##############################################################################
    return saliency


def make_adversarial_attack(X, target_y, model, max_iter=100, verbose=True):
    """
    Generate an adversarial attack that is close to X, but that the model classifies
    as target_y.

    Inputs:
    - X: Input image; Tensor of shape (1, 3, 224, 224)
    - target_y: An integer in the range [0, 1000)
    - model: A pretrained CNN
    - max_iter: Upper bound on number of iteration to perform
    - verbose: If True, it prints the pogress (you can use this flag for debugging)

    Returns:
    - X_adv: An image that is close to X, but that is classifed as target_y
    by the model.
    """
    # Initialize our adversarial attack to the input image, and make it require
    # gradient
    X_adv = X.clone()
    X_adv = X_adv.requires_grad_()

    learning_rate = 1
    ##############################################################################
    # TODO: Generate an adversarial attack X_adv that the model will classify    #
    # as the class target_y. You should perform gradient ascent on the score     #
    # of the target class, stopping when the model is fooled.                    #
    # When computing an update step, first normalize the gradient:               #
    #   dX = learning_rate * g / ||g||_2                                         #
    #                                                                            #
    # You should write a training loop.                                          #
    #                                                                            #
    # HINT: For most examples, you should be able to generate an adversarial     #
    # attack in fewer than 100 iterations of gradient ascent.                    #
    # You can print your progress over iterations to check your algorithm.       #
    ##############################################################################
    # Replace "pass" statement with your code
    # Khởi tạo ảnh tấn công từ ảnh gốc và cho phép tính toán gradient
    X_adv = X.clone()
    X_adv = X_adv.requires_grad_()

    learning_rate = 1
    
    # Đảm bảo mô hình ở chế độ evaluation
    model.eval()

    for i in range(max_iter):
        # 1. Forward pass: Tính điểm số dự đoán cho ảnh hiện tại
        scores = model(X_adv) # shape (1, 1000)

        # 2. Kiểm tra xem đã đánh lừa được mô hình chưa
        _, pred = scores.max(1)
        if pred == target_y:
            if verbose:
                print(f'Successfully fooled the model at iteration {i}!')
            break

        # 3. Lấy điểm số của lớp mục tiêu (target class score)
        target_score = scores[0, target_y]

        # 4. Backward pass: Tính gradient của target_score đối với X_adv
        target_score.backward()

        # 5. Cập nhật ảnh bằng Gradient Ascent
        with torch.no_grad():
            # Lấy gradient và chuẩn hóa theo L2 norm như yêu cầu
            # dX = learning_rate * g / ||g||_2
            g = X_adv.grad
            dX = learning_rate * g / torch.norm(g)
            
            # Cập nhật X_adv (Ascent vì chúng ta muốn tối đa hóa điểm số)
            X_adv.data += dX
            
            # Xóa gradient để chuẩn bị cho vòng lặp tiếp theo
            X_adv.grad.zero_()

        if verbose and i % 10 == 0:
            print(f'Iteration {i}: target class score {target_score.item():.4f}')
    ##############################################################################
    #                             END OF YOUR CODE                               #
    ##############################################################################
    return X_adv


def class_visualization_step(img, target_y, model, **kwargs):
    """
    Performs gradient step update to generate an image that maximizes the
    score of target_y under a pretrained model.

    Inputs:
    - img: random image with jittering as a PyTorch tensor
    - target_y: Integer in the range [0, 1000) giving the index of the class
    - model: A pretrained CNN that will be used to generate the image

    Keyword arguments:
    - l2_reg: Strength of L2 regularization on the image
    - learning_rate: How big of a step to take
    """

    l2_reg = kwargs.pop("l2_reg", 1e-3)
    learning_rate = kwargs.pop("learning_rate", 25)
    ########################################################################
    # TODO: Use the model to compute the gradient of the score for the     #
    # class target_y with respect to the pixels of the image, and make a   #
    # gradient step on the image using the learning rate. Don't forget the #
    # L2 regularization term!                                              #
    # Be very careful about the signs of elements in your code.            #
    # Hint: You have to perform inplace operations on img.data to update   #
    # the generated image using gradient ascent & reset img.grad to zero   #
    # after each step.                                                     #
    ########################################################################
    # Replace "pass" statement with your code
    l2_reg = kwargs.pop("l2_reg", 1e-3)
    learning_rate = kwargs.pop("learning_rate", 25)
    
    ########################################################################
    # TODO: Implement the gradient step.                                   #
    ########################################################################
    # 1. Forward pass: Tính điểm số dự đoán cho ảnh hiện tại
    scores = model(img) # shape (1, 1000)
    
    # 2. Lấy điểm số của lớp mục tiêu (sy)
    target_score = scores[0, target_y]
    
    # 3. Tính toán số hạng điều chuẩn L2: R(I) = l2_reg * ||I||^2
    # Lưu ý: chúng ta muốn tối đa hóa (sy - R(I))
    l2_loss = l2_reg * torch.norm(img)**2
    
    # 4. Hàm mục tiêu tổng hợp cần tối đa hóa
    loss = target_score - l2_loss
    
    # 5. Backward pass: Tính gradient của loss đối với các pixel ảnh
    loss.backward()
    
    # 6. Cập nhật ảnh bằng Gradient Ascent
    with torch.no_grad():
        # d_img = learning_rate * gradient
        # Cập nhật inplace vào img.data
        img.data += learning_rate * img.grad.data
        
        # Reset gradient về 0 sau mỗi bước để không bị tích tụ
        img.grad.zero_()
    ########################################################################
    #                             END OF YOUR CODE                         #
    ########################################################################
    return img
