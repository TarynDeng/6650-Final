# Runbook: run the beat-buy-and-hold study on the Learner Lab Spark cluster

Written for a coding agent (Codex or similar) working in the user's Mac terminal. Follow the steps in order. Each step lists the command, what success looks like, and what to do if it does not. The study's design is in `docs/beat_buy_and_hold.md`; do not change it.

## 0. Rules (read first)

**Licensed data (WRDS / CRSP).** The CRSP files are licensed. WRDS terms forbid giving their contents to AI tools, and that includes you: whatever you read goes to your model provider.

* Never open, print, `cat`, `head`, `tail`, `less`, grep, parse, preview or summarize any of these:
  * `crsp/` on the Mac and `~/crsp/` on the master;
  * `~/6650-Final/data/bh/` (prices built from CRSP);
  * under `~/6650-Final/results_bh/`: `runs/`, `logs/`, `models/`, `post/`, and `summary/stock_years.csv`.
* Use only file names and sizes (`ls -la`, `du -sh`), and the scripts' own console output. The scripts print only counts and progress.
* `results_bh/summary/summary.md`, `methods.csv` and `comparisons.csv` hold group-level averages and may be read and shared.
* Never commit `crsp/`, `data/bh/` or `results_bh/` to git (`.gitignore` already excludes them), and never upload them anywhere.

**Do not change the experiment.** Do not edit code or settings (`src/bh_config.py`: decision interval, steps, seeds, folds, features, fees). If something fails, stop and report the error lines to the user. Error lines are fine to share; data rows are not.

**Money.** The Learner Lab budget is $50 for the whole course. The 8 machines cost about $0.77 per hour together. Stop the Spark processes and tell the user when the run is done.

**Credentials.** Never ask for or type the user's AWS, WRDS or Learner Lab passwords. The only key you use is the SSH key file below.

## 1. Facts about this setup

| Item | Value |
| --- | --- |
| Region | us-east-1 (AWS Academy Learner Lab; sessions last 4 hours) |
| Master | instance `i-06f7611074bf6fbda`, user `ubuntu`, private IP `172.31.16.176` |
| Master public IP | **changes every time the lab restarts**: ask the user for the current one (EC2 console, instance `6650-master`, "Public IPv4 address") |
| Workers | 7 machines; their private IPs are already in `~/workers.txt` on the master |
| SSH key (Mac) | `sl2425-dsan6k-f2026.pem`, in the user's `6650_final_configuration` folder |
| Code on the master | `~/6650-Final` (a clone of `main`); Python environment `~/venv`, loaded by `source ~/spark-env.sh` |
| New code | `6650-final-bh.tar.gz` (only the files this study adds or changes) |
| Data on the Mac | the `crsp` folder from `fetch_wrds.py`: `daily.csv.gz`, `members.csv.gz`, `names.csv.gz`, `spy.csv.gz`, `vix.csv`, `manifest.json`. Upload the folder as it is; do not unzip anything (unzipped `.csv` files would also work) |
| Machines | m6i.large, Ubuntu 26.04; Spark 4.3.0 standalone (master port 7077, web UI 8080) |

## 2. Before starting: ask the user two things

1. Is the Learner Lab session running? The lab page shows a green dot next to "AWS". If not, the user clicks **Start Lab** and waits for the green dot.
2. What is the master's current public IP?

Set these in the Mac terminal (replace the IP):

```bash
cd ~/path/to/6650_final_configuration      # the folder with the .pem key; ask the user for the path if unsure
KEY=sl2425-dsan6k-f2026.pem
MASTER=<public IP from the user>
chmod 400 $KEY
```

## 3. Check the files on the Mac (names and sizes only)

```bash
ls -la $KEY crsp/ 6650-final-bh.tar.gz
```

Success: `crsp/` lists `daily.csv.gz` (by far the largest), `members.csv.gz`, `names.csv.gz`, `spy.csv.gz`, `vix.csv` and `manifest.json`; `6650-final-bh.tar.gz` is about 45 KB. If the tar file is in `~/Downloads`, use that path in step 4. Do not open any file in `crsp/`.

## 4. Upload data and code to the master

```bash
scp -i $KEY -r crsp 6650-final-bh.tar.gz ubuntu@$MASTER:~
```

If asked "Are you sure you want to continue connecting (yes/no)?", answer `yes`; a new IP triggers this once. Success: the command returns without errors (one to three minutes).

| Error | Cause | Fix |
| --- | --- | --- |
| `Operation timed out` | wrong or old IP, or the lab session has ended | ask the user for the current IP and whether the lab dot is green |
| `Permission denied (publickey)` | wrong key or user | the key must be `sl2425-dsan6k-f2026.pem` and the user `ubuntu` |

## 5. Unpack the code and build the dataset on the master

Log in:

```bash
ssh -i $KEY ubuntu@$MASTER
```

Then, on the master (prompt `ubuntu@ip-172-31-16-176`):

```bash
cd ~/6650-Final && tar xzf ~/6650-final-bh.tar.gz
source ~/spark-env.sh
python -m pytest -q tests/test_bh.py
```

Success: `19 passed`.

```bash
python experiments/build_bh_data.py --source crsp --crsp-dir ~/crsp
```

Success (about one to three minutes): a table of stock counts, then `Wrote /home/ubuntu/6650-Final/data/bh`:

```text
group  role
high   train     12
       unseen     6
low    train     12
       unseen     6
```

Report this table to the user; it holds counts only. If either group has fewer stocks, report the numbers and continue.

## 6. Copy code and data to the workers, start Spark

```bash
bash cluster/cluster.sh sync
bash cluster/cluster.sh start
```

Success: `synced <ip>` once for each of the 7 workers, then a final line like:

```text
master spark://172.31.16.176:7077: ALIVE, 7 workers alive, 14 cores
```

If `start` says a master or worker is already running, run `bash cluster/cluster.sh status` instead. If fewer than 7 workers are alive, run `bash cluster/cluster.sh stop`, then `start` again; if that does not fix it, report which IPs are missing.

## 7. Smoke test (about 2 minutes)

```bash
spark-submit --master spark://172.31.16.176:7077 experiments/spark_bh.py \
  --groups high --folds 2025 --algos ppo --seeds 0 --steps 2000 --results ~/bh_smoke
```

Success: Spark warnings, then `1 jobs to run on 14 worker cores`, `[1/1] ppo_high_f2025_s0`, and a last line `Summary: /home/ubuntu/bh_smoke/summary/summary.md`. A Python traceback means stop and report its last 20 lines.

## 8. Full run (about 2 to 2.5 hours, 72 training jobs)

First ask the user to click **Start Lab** once more on the lab page: this resets the 4-hour session timer. Then, on the master:

```bash
cd ~/6650-Final
nohup spark-submit --master spark://172.31.16.176:7077 experiments/spark_bh.py > ~/bh_run.log 2>&1 &
```

`nohup ... &` keeps the run going if SSH disconnects or the Mac sleeps.

Watch the progress, for example every 10 to 15 minutes:

```bash
grep -E '^\[|jobs to run|Summary|Error|Traceback' ~/bh_run.log | tail -n 5
bash ~/6650-Final/cluster/cluster.sh status
```

Progress lines look like `[17/72] dqn_high_f2023_s1  2410s`. PPO jobs finish in about 10 minutes, DQN jobs in about 30 to 45. After all 72, the log shows the baselines and ensembles step, then `Summary: /home/ubuntu/6650-Final/results_bh/summary/summary.md`.

## 9. If the run is interrupted

The usual cause is the 4-hour session ending: the machines are stopped and SSH times out.

1. Ask the user to click **Start Lab** and wait for the green dot, then ask for the new public IP.
2. Log in again (step 2's variables, then `ssh -i $KEY ubuntu@$MASTER`), then run:

   ```bash
   source ~/spark-env.sh && cd ~/6650-Final
   bash cluster/cluster.sh start
   nohup spark-submit --master spark://172.31.16.176:7077 experiments/spark_bh.py > ~/bh_run.log 2>&1 &
   ```

Finished jobs are skipped automatically: only the missing ones run. Do not delete `results_bh/`.

## 10. Collect the summary

On the Mac:

```bash
mkdir -p bh_summary
for f in summary.md methods.csv comparisons.csv; do
  scp -i $KEY "ubuntu@$MASTER:~/6650-Final/results_bh/summary/$f" bh_summary/
done
```

Give the user `bh_summary/summary.md`. These three files are group-level and may be shared. Do not copy `stock_years.csv` or anything else from `results_bh/` into a chat.

## 11. Shut down

On the master:

```bash
bash ~/6650-Final/cluster/cluster.sh stop
```

Then tell the user the run is done. They can stop the 8 instances in the EC2 console (select all, Instance state, Stop), or let the lab session end, which stops them automatically.

## 12. Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| SSH or scp: `Operation timed out` | public IP changed, or the lab session ended | ask for the new IP, or ask the user to click Start Lab |
| Console shows "not authorized", `voc-cancel-cred` | lab session ended | user clicks Start Lab |
| `No module named 'src'` | not in `~/6650-Final` | `cd ~/6650-Final` and rerun |
| `spark-submit: command not found` | environment not loaded | `source ~/spark-env.sh` |
| `Connection refused` to `172.31.16.176:7077` | Spark not started | `bash cluster/cluster.sh start` |
| `status` shows fewer than 7 workers | a worker did not start or lost contact | `stop`, then `start`; report the missing IPs if it persists |
| `missing daily.csv.gz (or daily.csv)` | data not uploaded or in another folder | check `ls -la ~/crsp` (names only), repeat step 4 |
| A job's traceback in `~/bh_run.log` | a bug | stop; send the user the traceback's last 20 lines; do not edit code |
| Disk full (`No space left on device`) | old outputs | report `df -h /`; do not delete anything without asking |
