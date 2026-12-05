# Event-based Vision for Online Inference of Fine-Grained Manipulation Actions

## Description
This project implements deep learning models for processing and transforming event-based data into actionable insights. It includes tools for event data conversion, neural network training, and performance evaluation for specific tasks.

## Installation
1. Clone this repository:
```bash
git clone https://github.com/DaniDeniz/event_manipulation_actions.git
cd event_manipulation_actions
```
2. Install dependencies. You can use the provided Dockerfile to set up the environment:
```bash
docker build -t event_model_project .
```

## Usage
Run the main script to start training or testing data:
```bash
python main.py
```

To visualize online inference or attention, use:  
```bash
python performance_event_model_transformer.py
```

**Note:** This script requires a separate Conda environment. Set it up using the provided YAML file:  
```bash
conda env create -f environment.yml
```


## File Structure
- `main.py` - Main script for training and testing data.  
- `custom_dataset.py` - Defines custom datasets.  
- `load_data.py` - Handles data loading and preprocessing.  
- `performance_event_model_transformer.py` - Data visualization and online inference.  
- `models/` - Folder containing custom deep learning model architectures.  
- `data/` - Scripts for splitting data into train, validation, and test.  
- `ugr_events_gen/` - Scripts for extracting events and videos from AEDAT files.  
- `code_video/` - The same code as for events, adapted for a video-based approach.
- `Dockerfile` - Environment setup for running the project using Docker.  
- `environment.yml` - Conda environment configuration file with dependencies.

## Citation
[1] A. Novo, D. Deniz, C. Fermuller, S.F. Romero, F. Barranco. (2027) "Event-based Vision for Online Inference of Fine-Grained Manipulation Actions ". Engineering Applications of Artificial Intelligence. *[arXiv preprint arXiv:2307.14332](https://arxiv.org/abs/2307.14332)*.

[2] D. Deniz, E. Ros, C. Fermuller, & F. Barranco. (2023). "When Do Neuromorphic Sensors Outperform cameras? Learning from Dynamic Features". In 2023 57th Annual Conference on Information Sciences and Systems (CISS) (pp. 1-6). IEEE.


## Acknowledgments
We acknowledge the Telluride Neuromorphic Cognition Engineering Workshop (http://www.ine-web.org) for the fruitful discussions on neuromorphic cognition and their participants for helping with the recording of the dataset.
