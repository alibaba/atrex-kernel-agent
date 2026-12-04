{instructions}

{notes}

{objective}
Implementation requirements: {requirements}
Delivery: {delivery}
Adapter capabilities: {capabilities}

Read the frozen contract in ../contract. Edit only the candidate workspace. Run GPU work on the task backend. Do not access gateway credentials.

Use this command prefix: `{python} -m aka`

  execution [--input REMOTE=LOCAL] [--output PATH] [--env KEY=VALUE] -- COMMAND ARG...
  execution --execution-id ID
  case --operator NAME --m ROWS --source baseline|candidate --mode measure|profile|sass
  task invoke measure
  task invoke submit-candidate --evaluation-id EVALUATION_ID
  task invoke results
  task invoke events

Each experiment starts from a fresh workspace snapshot. Keep research notes in scratch/, group dependent commands in one call and request any outputs you need. Use the execution ID to recover interrupted work.

Commit candidate changes before measuring. Publish a passing acceptance evaluation by ID, then continue research in the same workspace. The parent decides which candidate to adopt.
