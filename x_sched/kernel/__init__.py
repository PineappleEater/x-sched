"""The Hub and the solver, the agent for the nodes, and what moves files between them.

hub*.py      the Hub, which decides where jobs run. hub.py has the main loop
solver*.py   where the next jobs run: a pure function of a snapshot
agent.py     the one file that runs on every node, built from x_sched/agent_src/
relay*.py    copies files from node to node
colab*.py    runs one job on a Colab machine
xctl.py      the command `xctl`

docs/architecture.md says what each file does.
"""
