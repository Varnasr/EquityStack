# Social sector

`composite_index.py` combines several indicators into one score. The direction of
each indicator, the normalisation and the weights are arguments, and the choices
are recorded on the result. `rank_sensitivity` shows how far the ranking moves
when the normalisation changes.

`public_health_access_index.py` averages access indicators that already share a
scale. Pass `normalise=True` when the units differ.

Tools: `pandas`, `numpy`
