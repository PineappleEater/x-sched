"""The agent of a node that runs in the test."""
import json
from pathlib import Path

from x_sched.kernel.agent import Agent


def new_agent(folder, **config):
    """An agent that keeps everything in `folder`. It is the node n1, without a GPU and without a Hub."""
    root = Path(folder).resolve()
    work = Path(config.get('work', root / 'work'))
    for path in (root, work):
        path.mkdir(parents=True, exist_ok=True)
    (root / 'key').write_text('k')
    file = root / 'agent.json'
    file.write_text(json.dumps({'host': 'n1', 'hub': 'http://127.0.0.1:1', 'key_file': str(root / 'key'), 'root': str(root / 'state'), 'gpu_source': 'none', **config, 'work': str(work)}))
    return Agent(str(file))


def bare_agent(**attributes):
    """An agent that has only these attributes, to ask one of its methods."""
    agent = Agent.__new__(Agent)
    vars(agent).update(attributes)
    return agent
