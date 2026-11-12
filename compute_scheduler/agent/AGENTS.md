# Compute allocation

Use the installed [Compute Scheduler skill](SKILL.md) for laboratory jobs.
Read the deployment's private policy and data instructions first. Submit through
`compute-scheduler`; declare inputs with `--needs` and dependencies with `--after`.
Never substitute an SSH-launched GPU process for a rejected submission. Policy is
the resource source of truth; this fragment grants no data, budget or machine
permissions. Deployment-specific session watchers and research criteria stay in
the private workspace.
