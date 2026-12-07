"""The three settings every part of the project uses. Change them here, or with the
flags in run_all.py, instead of in every file.

FOLDER       the project folder (in Colab: /content/drive/MyDrive/project)
DATA_SOURCE  'synthetic' or 'real'
SPLIT        'val' while tuning, 'test' only once at the end
"""
import os

# each one can also be set from outside with an environment variable
FOLDER = os.environ.get('SKETCHSEARCH_FOLDER', '/content/drive/MyDrive/project')
DATA_SOURCE = os.environ.get('SKETCHSEARCH_DATA_SOURCE', 'synthetic')
SPLIT = os.environ.get('SKETCHSEARCH_SPLIT', 'val')
