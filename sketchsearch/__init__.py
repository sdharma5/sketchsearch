"""Sketch-Based Near-Neighbor Indexing of Cellular Neighborhoods in Spatial Omics Data.

Authors: Sai, Yash and Shaker

Modules:
    tissues     simulated tissues and neighborhood profiles (SimSpace)
    shared      functions every step uses: loading data, the split, exact search, timing, grading, saving
    exact       split.json, exact search (the answer key) and the combined results table
    minhash     weighted and binary MinHash signatures and signature scans
    lsh         the LSH index
    comparison  LSH compared with k-means, k-d tree, HNSW and FAISS
    hexagon     hexagonal ring profiles, which also record where the cell types lie around a cell
    cli         the sketchsearch command for searching your own data

To run the whole project:  python run_all.py --folder <project folder>
To search your own cells:  sketchsearch cells.csv -o neighbors.csv
"""
