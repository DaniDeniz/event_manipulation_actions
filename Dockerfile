FROM nvcr.io/nvidia/pytorch:21.09-py3
RUN apt-get update -y; apt-get upgrade -y
RUN apt-get install screen libgl1-mesa-dev -y
RUN pip install -U pip
RUN pip install numba==0.52.0 scipy==1.6.3 scikit-learn pandas==1.3.4 wandb plotly==5.3.1 matplotlib==3.4.3 opencv-python-headless==4.5.5.64
RUN pip install "git+https://github.com/facebookresearch/pytorchvideo.git@0.1.3"
RUN pip install barbar
RUN pip install -U albumentations==1.0.0
RUN pip install aedat
RUN pip install seaborn
RUN pip install dv