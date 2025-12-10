#!/bin/bash

# Script to start training using config.yaml
# This script passes the config.yaml file to train.py which will load and use all settings

CONFIG_FILE="config.yaml"
TRAIN_SCRIPT="RAFT/train.py"

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: $CONFIG_FILE not found!"
    exit 1
fi

# Check if train script exists
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: $TRAIN_SCRIPT not found!"
    exit 1
fi

# Detect which Python to use (prefer the one that will run training)
PYTHON_CMD="python"
if ! command -v python &> /dev/null; then
    PYTHON_CMD="python3"
fi

# Create checkpoints directory if it doesn't exist (try with yaml, fallback to default)
$PYTHON_CMD -c "import yaml, os; config = yaml.safe_load(open('$CONFIG_FILE')); checkpoint_dir = config.get('runtime', {}).get('checkpoint_dir', 'checkpoints'); os.makedirs(checkpoint_dir, exist_ok=True)" 2>/dev/null || mkdir -p checkpoints

# Print configuration info
echo "=================================================================================="
echo "Starting training with config.yaml"
echo "=================================================================================="
$PYTHON_CMD << 'PYTHON_SCRIPT'
import sys
import os

try:
    import yaml
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("Configuration Summary:")
    print(f"  Model: {config.get('model', 'raft')}")
    print(f"  Dataset path: {config.get('input', {}).get('data_input', {}).get('path', 'datasets')}")
    print(f"  Image pattern: {config.get('input', {}).get('data_input', {}).get('image_type', 'envelope_flow*.mat')}")
    image_resize = config.get('input', {}).get('data_input', {}).get('image_resize', {})
    print(f"  Image size: {image_resize.get('width', 900)}x{image_resize.get('height', 900)}")
    print(f"  Normalization: {config.get('input', {}).get('normalization', {}).get('type', 'global_minmax')}")
    print(f"  Output name: {config.get('output', {}).get('name', 'raft-ultrasound')}")
    print(f"  Batch size: {config.get('training', {}).get('raft', {}).get('batch_size', 1)}")
    print(f"  Learning rate: {config.get('training', {}).get('raft', {}).get('lr', 1e-4)}")
    print(f"  Num steps: {config.get('training', {}).get('raft', {}).get('num_steps', 10000)}")
    print(f"  GPUs: {config.get('runtime', {}).get('gpu', [0])}")
    print("=" * 80)
    print()
except ImportError:
    print("Note: PyYAML not available for preview, but training will continue...")
    print()
except Exception as e:
    print(f"Warning: Could not parse config.yaml: {e}")
    print("Proceeding with defaults...")
    print()
PYTHON_SCRIPT
echo ""

# Execute training with config file
cd RAFT
$PYTHON_CMD -u train.py --config ../config.yaml
cd ..

