Brain Tumor Segmentation using U-Net & PyTorch

This project uses deep learning for brain tumor segmentation from MRI scans using a custom U-Net model built in PyTorch. The model outputs pixel-wise segmentation of tumor regions from grayscale MRI images. I encourage you to try it and run visualize.py on your own device - either using the model I pretrained here (checkpoints/unet_model_epoch_26.pth), or by training your own model. If you simply want to see what the model can do, look at the example_predictions folder for some example outputs.

Overview:

The goals of this project were:
- Train a CNN for brain tumor segmentation
- Output pixel-wise binary classification using a U-Net architecture
- Show sample predictions next to ground truth masks

Model:

The model is a custom U-Net consisting of:
- Encoder (downsampling convolution blocks)
- Bottleneck layer
- Decoder (upsampling with skip connections)
- Final 1x1 convolution for binary segmentation

Dataset:

The project uses the LGG MRI Segmentation dataset from Kaggle.

Each sample includes:
- MRI scan image (.tif)
- Binary mask (_mask.tif)

Instructions:

1) create a virtual env
python -m venv venv
source venv/bin/activate (mac or linux)
venv\Scripts\activate (windows)

2) install dependencies
pip install torch torchvision numpy matplotlib pillow scikit-learn tqdm

3) download the kaggle MRI dataset and drop it into the project: https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

4) to use my pretrained model, download the file from the Drive link below and drop it into checkpoints/, otherwise it will train from scratch
https://drive.google.com/drive/u/0/folders/1QDwdkfGixQP8HZuu0-DqrLnXxOt6Z4qx

5) to train the model
python train.py

6) to test it on unseen samples
python visualize.py

## notes
If you are training the model from scratch, I recommend using remote GPUs from Google Colab in case your device does not support cuda.