#!/bin/bash
# setup_sbd_env.sh

echo "Creating isolated Python 3.9 environment for SBD..."

python3.9.6 -m venv .sbd_env

source .sbd_env/bin/activate
pip install --upgrade pip
pip install -r sbd-env.txt
deactivate

echo "SBD isolated environment successfully created at .sbd_env/"
