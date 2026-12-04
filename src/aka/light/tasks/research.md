{instructions}

{notes}

{objective}
Implementation requirements: {requirements}
Delivery: {delivery}
Adapter capabilities: {capabilities}

Read the frozen contract in ../contract. Edit only the candidate workspace. Run GPU work on the task backend. Do not access gateway credentials.

Run these commands with `{python} -m aka` from the candidate workspace.

- `task invoke results` shows baseline and candidate measurements, published candidates and the current frontier.
- `task invoke events [--after SEQ]` reads task events and parent feedback after a sequence number.
- If the contract provides `case.json`, use `case --list` to see case IDs and workload parameters. Pass an exact ID as one argument to `case --case-id ID --source SOURCE --mode MODE`. Choose `baseline` or `candidate` and use `measure` for latency, `profile` for an Nsight Compute report, or `sass` for executed-kernel disassembly.
- `execution [--input REMOTE=LOCAL] [--output PATH] [--env KEY=VALUE] -- COMMAND ARG...` runs a custom experiment on the task backend. Each call gets a fresh workspace snapshot, so group dependent commands in one call.
- `execution --execution-id ID` retrieves the original research execution and its output references after an interruption. If an output has an artifact ID, `execution --artifact SHA256 --save PATH` downloads it.
- `task invoke measure` runs full acceptance on the committed candidate. Use `task invoke measure --evaluation-id ID` to recover an existing evaluation.
- `task invoke submit-candidate --evaluation-id ID` publishes the candidate from a passing full acceptance evaluation.

Keep research notes in scratch/. After publishing, continue optimizing in the same workspace. The parent decides which candidate to adopt.
