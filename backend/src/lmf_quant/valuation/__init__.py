"""Company valuation (v2.0): discounted cash flow, scenarios, Monte Carlo on the assumptions and multiples.

Everything here is a CALCULATOR of the user's assumptions: the engine supplies the company's reported starting point
(``fundamentals.sheet``) and the arithmetic; growth, margins, discount rate and terminal growth are assumptions and
are returned with every result. Nothing is a forecast or a recommendation. Pure functions in ``dcf.py``; data and
defaults in ``services/valuation.py``.
"""
