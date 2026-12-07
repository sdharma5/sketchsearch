# Sphinx settings for the sketchsearch docs (built on Read the Docs)

project = 'sketchsearch'
author = 'Sai, Yash and Shaker'
copyright = '2026, ' + author
release = '0.1.0'

# myst_nb shows the tutorial notebooks; they are saved with their outputs, so nothing runs here
extensions = ['myst_nb']
nb_execution_mode = 'off'
myst_enable_extensions = ['dollarmath']

exclude_patterns = ['_build', '**.ipynb_checkpoints', 'make_figures.py']

html_title = 'Sketch-Based Near-Neighbor Indexing of Cellular Neighborhoods'
html_theme = 'sphinx_rtd_theme'
html_logo = '_static/logo.png'
html_theme_options = {'logo_only': True}
html_static_path = ['_static']
html_show_sphinx = False
