"""
The detective engine: an alternative core for the interrogation game.

One planner writes the case plan once; each turn a single strong "mind" call
reads the answer, keeps the investigator's notebook and chooses one move; a
fast speaker says it. The code grounds every judgement in words actually said
and applies the ending rules. See detective/engine.py for the loop.
"""
