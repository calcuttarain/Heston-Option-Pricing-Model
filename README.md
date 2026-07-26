# Heston Model for Option Pricing

This repository implements a multidimensional Heston Model for pricing Basket Options, based on the framework detailed in [^1].

Trajectory paths are simulated using Monte Carlo with an Euler-Maruyama discretisation scheme with full truncation. Model parameters are calibrated using historical market data.

[^1]: Korn, R., Korn, E., & Kroisandt, G. (2010). *Monte Carlo Methods and Models in Finance and Insurance* (1st ed.). CRC Press. https://doi.org/10.1201/9781420076196
