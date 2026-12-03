"""OMNIMESH Autonomy: self-directed learning loop + live "glass box" dashboard.

Two data sources share one event protocol (see events.py):

* ``sandbox``  - a self-contained numpy laboratory (world.py + learner.py + agent.py).
                 Runs anywhere, no GPU/PyTorch needed, and every number on the
                 dashboard is measured, not simulated.
* ``core``     - a bridge to the real OMNIMESH Core pipeline (core_bridge.py,
                 core_autopilot.py): tails auto_train.py state/history files and,
                 when PyTorch is available, previews checkpoint predictions.
"""
__version__ = "0.6.2+autonomy.1"
