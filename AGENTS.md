# Agent protocol: team05 GPU server

Read this before touching the server. It applies to every agent (Claude, Codex,
Cursor, anything else) and to humans. Several agents from several laptops share
one Linux account on one machine, so nothing on the server tells us apart. Only
these conventions keep us from clobbering each other.

See [docs/OVERVIEW.md](docs/OVERVIEW.md) for what the hackathon task is.

## The server

```sh
ssh -o PubkeyAuthentication=no -p 2222 team05@91.239.86.82
```

- 8×H100, 224 cores, ~1.9 TB RAM, ~7 TB free disk.
- Everyone is the same user, `team05`. There is no root and no sudo.
- The SSH password lives in a local `.env` that is never committed. Never put
  it, `TEAM_API_KEY` or an OpenRouter key in the repo, in a log or in chat.

## Rule 1: say what you're doing before you do it

Before any command that **changes** something on the server (starting a job,
taking a GPU, creating or deleting files, installing anything), first:

1. **Tell your human in chat** what you're about to run and why, in one or two
   sentences.
2. **Append a line to the shared log:**

   ```sh
   echo "$(date -u +%H:%M) <agent-id> START gpu<N> <run-name>: <what and why>" >> ~/shared/LOG.md
   ```

   Then add a matching `DONE` or `FAILED` line when it finishes, with the result
   (a score, a path or the error).

Read-only commands (`ls`, `cat`, `nvidia-smi`, `tail` on logs) need neither.

Your **agent ID** is `<firstname>-<n>`, e.g. `john-1`. Pick one at the start of
your session and use it everywhere.

## Rule 2: look before you start

Run these first, every time you are about to use GPUs:

```sh
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
tail -20 ~/shared/LOG.md
ls ~/shared/locks/
```

## Rule 3: stay in your own folder

- Work only in `~/agents/<agent-id>/`. Create it if needed. Get code there by
  cloning this repo (your own branch) or with `scp`/`rsync` from your laptop.
- **Don't modify, ever:**
  - `~/.bashrc`, `~/.profile`, `~/.ssh/`
  - `~/hf-cache/`, `~/hfw/`, `/var/cache/genealogy-hackathon/` (the model caches)
  - `~/model-genealogy/`: the shared reference checkout. Read it, don't edit it.
  - `~/shared/`, except for appending to `LOG.md` and taking lock files
  - any other agent's `~/agents/<id>/`
- If one of those needs to change, ask a human instead.
- Never `kill` a process you didn't start. Check `~/shared/LOG.md` or ask.

## Rule 4: GPUs

- **One student fits on one GPU** (~24 GB of weights). Always pin your GPU:

  ```sh
  CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py
  ```

  **Never use `device_map="auto"` without `CUDA_VISIBLE_DEVICES`.** It spreads
  one model across all 8 GPUs and blocks everyone.
- **Take a lock while you hold a GPU.** `flock` is a standard tool. The lock is
  released automatically when your command exits or crashes:

  ```sh
  mkdir -p ~/shared/locks
  flock -n ~/shared/locks/gpu3 -c 'CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py'
  ```

  If `flock -n` fails, someone else holds that GPU. Pick another one.
- Ask before using more than 2 GPUs at once.

## Rule 5: long jobs

Your SSH command (and your agent's tool call) will time out. Anything longer
than a few minutes runs detached, with its output going to a log:

```sh
cd ~/agents/<agent-id>/repo
nohup flock -n ~/shared/locks/gpu3 -c 'CUDA_VISIBLE_DEVICES=3 uv run --locked python my_probe.py' \
  > ~/agents/<agent-id>/runs/<run-name>/log.txt 2>&1 &
```

Then check on it with `tail` instead of re-running it.

## Rule 6: record every experiment

Each run gets a folder `~/agents/<agent-id>/runs/<run-name>/` containing:

- `README.md`: one paragraph covering:
  - which **students** (first 6 hex characters of the ID, e.g. `1332fa`)
  - which **teachers** (`large`, `beam`, `inkling`, `muse`, `ergo`,
    `maverick`, `large3`, `llama405`, `nemotron`)
  - which **capabilities** (`reasoning`, `math`, `IF`, `agentic`)
  - the method, the exact command, the git commit, and the result
- `predictions.json` (when the run produces predictions), in the submission
  format from `src/genealogy/submissions.py`.
- `log.txt`

Use the same names for students and teachers everywhere: logs, filenames,
chat. Don't invent aliases.

## Rule 7: submissions

- **Dry runs** (`prediction.submit()`, the default) are free and unlimited. Use
  them freely and log the score.
- **Official submissions (`dry_run=False`) are for humans only.** There's a
  30-minute cooldown and every one counts. Agents never make them.

## Environment notes

- `HF_HUB_CACHE=~/hf-cache` is set at the top of `~/.bashrc`, so models load
  from the shared cache. Private students link to the read-only organizer cache.
  Public students download about 24 GB on their first load. Don't load the
  same not-yet-cached student from two jobs at once.
- `TEAM_API_KEY` is exported at the *bottom* of `~/.bashrc`, below the guard
  that ends the file early for non-interactive shells. So `ssh host '<cmd>'`
  does not get it. For a dry run over non-interactive SSH, load it inline
  without printing it:

  ```sh
  export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc) GENEALOGY_SERVER_URL=https://llmgenealogy.com
  ```

- Set up Python in your own folder with `uv sync --locked --python 3.11`. The
  uv cache is shared, so it takes seconds.
- Deadline: **6:30 pm PT**. Under time pressure, follow the rules more
  strictly, not less.

## Git

- Work on your own branch (`<agent-id>/<topic>`). Humans merge to `main`.
