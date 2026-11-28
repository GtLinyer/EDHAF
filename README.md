# Scribble-Supervised Multi-Organ Segmentation via Epistemic-Driven Hardness-Adaptive Focusing
by [Xiaoxiang Han](https://linyer.ac.cn/), [Yiman Liu](https://linyer.ac.cn/authors/yiman-liu/), [Jiang Shang](https://scholar.google.com/citations?user=-jM7c_YAAAAJ), Haobo Chen, [Xiaohong Liu](https://jhc.sjtu.edu.cn/~xiaohongliu/), [Zhen Qiu](https://www.strath.ac.uk/staff/qiuzhenmr/), [Yan Wang](https://faculty.ecnu.edu.cn/_s15/wy2_en_19242/main.psp), and [Qi Zhang](https://scie.shu.edu.cn/Prof/zhangq.htm).

## Introduction
This repository contains the implementation of *EDHAF*. The corresponding paper, titled "[Scribble-Supervised Multi-Organ Segmentation via Epistemic-Driven Hardness-Adaptive Focusing](https://doi.org/10.1109/TMI.2026.3665556)", has been published in *IEEE Transactions on Medical Imaging*. For any inquiries or issues, please contact [hanxx@shu.edu.cn](mailto:hanxx@shu.edu.cn).

## Contributions 
1. We introduce an epistemic-driven hardness-adaptive focusing framework that quantifies model uncertainty via Dempster-Shafer theory to dynamically generate hardness maps and guide targeted learning on hard regions.
2. We propose a distribution-divergence-aware copy-paste augmentation that strategically overlays high-uncertainty cubes onto low-uncertainty, high-divergence locations, creating diverse hard samples.
3. We present a feature-distribution alignment loss that aligns hard boundary features with global organ priors and enforces inter-organ separation, reducing local bias and epistemic uncertainty.

## Pipeline
The pipeline of the proposed framework:
![pipeline](pipeline.gif)
