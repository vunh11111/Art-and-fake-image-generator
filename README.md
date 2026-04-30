# 🎨 Art & Fake Image Generator

[![Course](https://img.shields.io/badge/Course-EECS%20498--007%20%2F%20598--005-blue)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/WI2022/)
[![University](https://img.shields.io/badge/University-Michigan-maize)](https://umich.edu/)

This project leverages Artificial Intelligence to automatically generate novel images, transform photographs into artistic masterpieces, and explore how computers "see" and interpret the world through Deep Learning models.

---

## 🌟 Project Overview

This repository contains the implementation of **Assignment 6** for the **Deep Learning for Computer Vision** course (Winter 2022) at the **University of Michigan**. It covers four core pillars of Generative AI:

*   **Generative Models (VAEs & GANs):** Implementing Variational Autoencoders and Generative Adversarial Networks to synthesize new data, such as handwritten digits (MNIST).
*   **Artistic Style Transfer:** Merging the content of one image with the artistic style of another to create unique, high-fidelity artworks. 
*   **Guided Style Transfer:** Enhancing the style transfer process using spatial masks to apply specific styles to targeted regions of an image.
*   **Network Visualization:** Utilizing image gradients to generate Saliency Maps, Adversarial Examples, and Class Visualizations to "peek" inside the neural network's decision-making process. 

---

## 🚀 How to Run in Google Colab

To ensure all components and interactive visualizations render correctly in the Colab environment, please follow these steps:

1.  **Update IPython:**
    Before running any cells, open the **Terminal** in Colab or run the following command in a new code cell:
    ```bash
    pip install -U ipython
    ```
2.  **Restart Runtime:**
    Once the installation is complete, go to the menu and select `Runtime > Restart session` for the changes to take effect.
3.  **Mount Google Drive:**
    Ensure you have uploaded the assignment folder to your Drive and mounted it correctly to load the necessary `.py` helper files.

---

## 📚 Detailed Contents

| Notebook | Description |
| :--- | :--- |
| `variational_autoencoders.ipynb` | Generating new data and interpolating within the latent space. |
| `generative_adversarial_networks.ipynb` | Training adversarial networks to produce realistic imagery. |
| `network_visualization.ipynb` | Visualizing what a CNN actually "sees" and identifies. |
| `style_transfer.ipynb` | Performing artistic style blending and Guided Style Transfer. |

---

## 🎓 Academic Context

*   **Course:** EECS 498-007 / 598-005: Deep Learning for Computer Vision.
*   **Institution:** University of Michigan (Winter 2022).
*   **Instructor:** Justin Johnson.
