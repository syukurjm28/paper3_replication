Conditional Value Neural-Classical Forecast Combinations

Replication package accompanying the manuscript.



Repository Structure

code/          Source code

data/raw/      Raw data

results/       Results and outputs

docs/          Reproducibility documentation

manuscript/    Manuscript and supplementary materials

Main Scripts

bbca\_prob\_baselines.py

bbca\_prob\_var.py

bbca\_prob\_mcs.py

bbca\_prob\_scale.py

bbca\_prob\_novel.py

bbca\_prob\_h4h5.py

Reproducibility Settings

Random seeds: 42, 43, 44



Jump threshold: --max-jumps 5



Market regime: IHSG (^JKSE)



Data source: Yahoo Finance



Primary H4/H5 script: bbca\_prob\_h4h5.py



Cross-check script: h2\_split\_by\_period.py



Data

Raw market index data:



data/raw/JKSE.csv



SHA-256:



8dbdc04b1681b960a38f5826a7b059edc537b95b5abb844ae78bfc3c3bca21ca



Preregistered Commit

2bbf93cf2d411436a8d55261dd44c7aa7d0e7cb1



Documentation

docs/deviation\_log.md

docs/reproducibility\_statement.md

docs/repository\_verification.md

Notes

Outputs depending on the market-regime definition correspond to the IHSG-based (mkt) specification used for the registered analyses.



Superseded and exploratory outputs are clearly labelled.



Repository Version

Version: v1.0



Repository commit: c24e421522f3bac896c5ae3c10a7dd236f7fd755



Date archived: 1 December 2026

