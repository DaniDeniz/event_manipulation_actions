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

Run the performance script to visualize online inference or attention:
```bash
python main.py
```

## File Structure
- `main.py` - Main script for training and testing data.  
- `custom_dataset.py` - Defines custom datasets.  
- `load_data.py` - Handles data loading and preprocessing.  
- `performance_event_model_transformer.py` - Data visualization and online inference.  
- `models/` - Folder containing custom deep learning model architectures.  
- `data/` - Scripts for splitting data into train, validation, and test.  
- `ugr_events_gen/` - Scripts for extracting events and videos from AEDAT files.  
- `code_video/` - Scripts for splitting videos into training, validation, and testing sets.  
- `Dockerfile` - Environment setup for running the project using Docker.  