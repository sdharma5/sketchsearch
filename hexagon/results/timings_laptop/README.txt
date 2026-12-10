Timings used in the report, measured on Shaker's laptop (Windows, one CPU thread).

cost_val.csv     made by hexagon/scripts/cost.py, now sketchsearch.hexagon.cost():
                 bytes per profile and exact query time per description,
                 simulated tissue 10K seed 0, 200 practice queries.
fast_search.csv  made by an earlier version of hexagon/scripts/fast_search.py, now
                 sketchsearch.hexagon.fast_search(), with the same search code and
                 settings: setting 1 = 8 groups, 50 per turn; setting 2 = 16 groups,
                 100 per turn. Rows for the 10K and 100K simulated tissue
                 (10 cell types).

Running them again gives the same shares and scores (recall, shortlist size,
region matching, bytes); the times depend on the machine.
